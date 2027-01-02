// iq: moe_tc_kq_w64_mma_sb_exact.cuh - w64_tc_mma_sb_exact_g8

#pragma once

template <int GTYPE, bool ACCUM, bool FADD_RN>
__device__ __forceinline__ void w64_tc_mma_sb_exact_g8(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (&s_dx)[8][kW64TcExactBN], const int16_t* s_xhalf,
    int g, int tig, float (&dst)[8][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t0 = 2 * tig;
    if constexpr (GTYPE == kW64TcIQ4XS) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0);
        const float d1_all = w64_tc_smem_fp16_b2(blk1);
        const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
        const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
        const uint8_t* sl0 = blk0 + 4;
        const uint8_t* sl1 = blk1 + 4;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4)) - 32;
            const int ls1 = (((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4)) - 32;
            const uint32_t raw0 = w64_tc_smem_ld32_b2(blk0 + 8 + 16 * b + tig * 4);
            const uint32_t raw1 = w64_tc_smem_ld32_b2(blk1 + 8 + 16 * b + tig * 4);
            const int2 v0 = get_int_from_table_16((int) raw0, kvalues_iq4nl);
            const int2 v1 = get_int_from_table_16((int) raw1, kvalues_iq4nl);
            const int bs = b ^ g;
            const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
            const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            w64_tc_mma_m16n8k32(d, (uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v0.y, (uint32_t) v1.y, b0, b1);
            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
            if constexpr (!ACCUM) {
                dst[b][0] = (d0_all * dx01.x) * (float) (d[0] * ls0);
                dst[b][1] = (d0_all * dx01.y) * (float) (d[1] * ls0);
                dst[b][2] = (d1_all * dx01.x) * (float) (d[2] * ls1);
                dst[b][3] = (d1_all * dx01.y) * (float) (d[3] * ls1);
            } else if constexpr (FADD_RN) {
                dst[b][0] = __fadd_rn(dst[b][0], (d0_all * dx01.x) * (float) (d[0] * ls0));
                dst[b][1] = __fadd_rn(dst[b][1], (d0_all * dx01.y) * (float) (d[1] * ls0));
                dst[b][2] = __fadd_rn(dst[b][2], (d1_all * dx01.x) * (float) (d[2] * ls1));
                dst[b][3] = __fadd_rn(dst[b][3], (d1_all * dx01.y) * (float) (d[3] * ls1));
            } else {
                dst[b][0] += (d0_all * dx01.x) * (float) (d[0] * ls0);
                dst[b][1] += (d0_all * dx01.y) * (float) (d[1] * ls0);
                dst[b][2] += (d1_all * dx01.x) * (float) (d[2] * ls1);
                dst[b][3] += (d1_all * dx01.y) * (float) (d[3] * ls1);
            }
        }
    } else if constexpr (GTYPE == kW64TcQ3K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 108);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 108);
        const uint32_t hm0_lo = w64_tc_smem_ld32_b2(blk0 + tig * 4);
        const uint32_t hm0_hi = w64_tc_smem_ld32_b2(blk0 + 16 + tig * 4);
        const uint32_t hm1_lo = w64_tc_smem_ld32_b2(blk1 + tig * 4);
        const uint32_t hm1_hi = w64_tc_smem_ld32_b2(blk1 + 16 + tig * 4);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(blk0 + 32 + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(blk1 + 32 + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const int s0_lo = q3_k_scale_at(blk0 + 96, 2 * b + 0);
                const int s0_hi = q3_k_scale_at(blk0 + 96, 2 * b + 1);
                const int s1_lo = q3_k_scale_at(blk1 + 96, 2 * b + 0);
                const int s1_hi = q3_k_scale_at(blk1 + 96, 2 * b + 1);
                const uint32_t r0_lo = ((raw0_lo >> shift) & 0x03030303u) | (((hm0_lo >> b) & 0x01010101u) << 2);
                const uint32_t r0_hi = ((raw0_hi >> shift) & 0x03030303u) | (((hm0_hi >> b) & 0x01010101u) << 2);
                const uint32_t r1_lo = ((raw1_lo >> shift) & 0x03030303u) | (((hm1_lo >> b) & 0x01010101u) << 2);
                const uint32_t r1_hi = ((raw1_hi >> shift) & 0x03030303u) | (((hm1_hi >> b) & 0x01010101u) << 2);
                const uint32_t a0 = w64_tc_fold3(r0_lo, s0_lo);
                const uint32_t a2 = w64_tc_fold3(r0_hi, s0_hi);
                const uint32_t a1 = w64_tc_fold3(r1_lo, s1_lo);
                const uint32_t a3 = w64_tc_fold3(r1_hi, s1_hi);
                const int bs = b ^ g;
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                if constexpr (!ACCUM) {
                    dst[b][0] = d0_all * dx01.x * (float) (-d[0]);
                    dst[b][1] = d0_all * dx01.y * (float) (-d[1]);
                    dst[b][2] = d1_all * dx01.x * (float) (-d[2]);
                    dst[b][3] = d1_all * dx01.y * (float) (-d[3]);
                } else if constexpr (FADD_RN) {
                    dst[b][0] = __fadd_rn(dst[b][0], d0_all * dx01.x * (float) (-d[0]));
                    dst[b][1] = __fadd_rn(dst[b][1], d0_all * dx01.y * (float) (-d[1]));
                    dst[b][2] = __fadd_rn(dst[b][2], d1_all * dx01.x * (float) (-d[2]));
                    dst[b][3] = __fadd_rn(dst[b][3], d1_all * dx01.y * (float) (-d[3]));
                } else {
                    dst[b][0] += d0_all * dx01.x * (float) (-d[0]);
                    dst[b][1] += d0_all * dx01.y * (float) (-d[1]);
                    dst[b][2] += d1_all * dx01.x * (float) (-d[2]);
                    dst[b][3] += d1_all * dx01.y * (float) (-d[3]);
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 80);
        const float m0_all = w64_tc_smem_fp16_b2(blk0 + 82);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 80);
        const float m1_all = w64_tc_smem_fp16_b2(blk1 + 82);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(blk0 + 16 + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(blk0 + 16 + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(blk1 + 16 + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(blk1 + 16 + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const uint8_t c0_lo = blk0[2 * b + 0], c0_hi = blk0[2 * b + 1];
                const uint8_t c1_lo = blk1[2 * b + 0], c1_hi = blk1[2 * b + 1];
                const uint32_t a0 = w64_tc_fold2(raw0_lo >> shift, c0_lo);
                const uint32_t a2 = w64_tc_fold2(raw0_hi >> shift, c0_hi);
                const uint32_t a1 = w64_tc_fold2(raw1_lo >> shift, c1_lo);
                const uint32_t a3 = w64_tc_fold2(raw1_hi >> shift, c1_hi);
                const int m0_lo = (int) (c0_lo >> 4), m0_hi = (int) (c0_hi >> 4);
                const int m1_lo = (int) (c1_lo >> 4), m1_hi = (int) (c1_hi >> 4);
                const int bs = b ^ g;
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                const int u0_x = (int) s_xhalf[(b * 2 + 0) * kW64TcExactBN + t0];
                const int u0_y = (int) s_xhalf[(b * 2 + 0) * kW64TcExactBN + t0 + 1];
                const int u1_x = (int) s_xhalf[(b * 2 + 1) * kW64TcExactBN + t0];
                const int u1_y = (int) s_xhalf[(b * 2 + 1) * kW64TcExactBN + t0 + 1];
                if constexpr (!ACCUM) {
                    dst[b][0] = dx01.x * (d0_all * (float) d[0] - m0_all * (float) (u0_x * m0_lo + u1_x * m0_hi));
                    dst[b][1] = dx01.y * (d0_all * (float) d[1] - m0_all * (float) (u0_y * m0_lo + u1_y * m0_hi));
                    dst[b][2] = dx01.x * (d1_all * (float) d[2] - m1_all * (float) (u0_x * m1_lo + u1_x * m1_hi));
                    dst[b][3] = dx01.y * (d1_all * (float) d[3] - m1_all * (float) (u0_y * m1_lo + u1_y * m1_hi));
                } else if constexpr (FADD_RN) {
                    dst[b][0] = __fadd_rn(dst[b][0], dx01.x * (d0_all * (float) d[0] - m0_all * (float) (u0_x * m0_lo + u1_x * m0_hi)));
                    dst[b][1] = __fadd_rn(dst[b][1], dx01.y * (d0_all * (float) d[1] - m0_all * (float) (u0_y * m0_lo + u1_y * m0_hi)));
                    dst[b][2] = __fadd_rn(dst[b][2], dx01.x * (d1_all * (float) d[2] - m1_all * (float) (u0_x * m1_lo + u1_x * m1_hi)));
                    dst[b][3] = __fadd_rn(dst[b][3], dx01.y * (d1_all * (float) d[3] - m1_all * (float) (u0_y * m1_lo + u1_y * m1_hi)));
                } else {
                    dst[b][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (u0_x * m0_lo + u1_x * m0_hi));
                    dst[b][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (u0_y * m0_lo + u1_y * m0_hi));
                    dst[b][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (u0_x * m1_lo + u1_x * m1_hi));
                    dst[b][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (u0_y * m1_lo + u1_y * m1_hi));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2_0) {
#pragma unroll
        for (int q2b = 0; q2b < 4; ++q2b) {
            const uint8_t* p0 = blk0 + 18 * q2b;
            const uint8_t* p1 = blk1 + 18 * q2b;
            const float d0_all = w64_tc_smem_fp16_b2(p0);
            const float d1_all = w64_tc_smem_fp16_b2(p1);
#pragma unroll
            for (int half32 = 0; half32 < 2; ++half32) {
                const int b = 2 * q2b + half32;
                const uint8_t* qs0_p = p0 + 2 + 8 * half32;
                const uint8_t* qs1_p = p1 + 2 + 8 * half32;
                const uint32_t a0 = w64_tc_q2_0_byte((uint32_t) qs0_p[tig]);
                const uint32_t a2 = w64_tc_q2_0_byte((uint32_t) qs0_p[4 + tig]);
                const uint32_t a1 = w64_tc_q2_0_byte((uint32_t) qs1_p[tig]);
                const uint32_t a3 = w64_tc_q2_0_byte((uint32_t) qs1_p[4 + tig]);
                const int bs = b ^ g;
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                if constexpr (!ACCUM) {
                    dst[b][0] = d0_all * dx01.x * (float) d[0];
                    dst[b][1] = d0_all * dx01.y * (float) d[1];
                    dst[b][2] = d1_all * dx01.x * (float) d[2];
                    dst[b][3] = d1_all * dx01.y * (float) d[3];
                } else if constexpr (FADD_RN) {
                    dst[b][0] = __fadd_rn(dst[b][0], d0_all * dx01.x * (float) d[0]);
                    dst[b][1] = __fadd_rn(dst[b][1], d0_all * dx01.y * (float) d[1]);
                    dst[b][2] = __fadd_rn(dst[b][2], d1_all * dx01.x * (float) d[2]);
                    dst[b][3] = __fadd_rn(dst[b][3], d1_all * dx01.y * (float) d[3]);
                } else {
                    dst[b][0] += d0_all * dx01.x * (float) d[0];
                    dst[b][1] += d0_all * dx01.y * (float) d[1];
                    dst[b][2] += d1_all * dx01.x * (float) d[2];
                    dst[b][3] += d1_all * dx01.y * (float) d[3];
                }
            }
        }
    }
#else
    (void) blk0; (void) blk1; (void) s_xq32; (void) s_dx; (void) s_xhalf; (void) g; (void) tig; (void) dst;
#endif
}

// Fast 4-warp = 64-row parallel EXACT 0-ULP GU kernel for Group A (IQ4_XS=23, Q2_K=10, Q3_K=11, Q2_0=42).
// Identical double-buffered cp.async.cg + 4-warp parallel architecture to m8_fast (12.5-20.5 KiB SMEM -> 4-6 CTAs/SM!),
// traversing kb in exact tree order {0,4,2,6,1,5,3,7} to reproduce native_gu_fused_kernel to 0.000000 ULP!
template <int TG>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_gu_exact_g8_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TG>();
    constexpr bool kNeedHalfXs = (TG == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[2][64 * SB_S];
        struct {
            float gate[kW64TcExactBN][32];
            float up[kW64TcExactBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcExactBN];
    __shared__ alignas(16) int16_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcExactBN) : 1];
    __shared__ int32_t s_tok[kW64TcExactBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);
    const int nb_x = 64;
    const size_t row_bytes = (size_t) 8 * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);
    constexpr int kKbOrd[8] = {0, 4, 2, 6, 1, 5, 3, 7};

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcExactBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        if (blob == nullptr) {
            iq_record_null_expert();
            iq_zero_hq_tile(hq, (int) (L.n_ff / 32), m_tile, r_start, r_start + r_cnt, tid, blockDim.x);
            continue;
        }
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 32;
        const uint8_t* const w_gate = blob + (size_t) m0 * row_bytes;
        const uint8_t* const w_up = blob + L.up_off + (size_t) m0 * row_bytes;

        w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, kKbOrd[0], tid, blob_lo, blob_hi);
        asm volatile("cp.async.commit_group;" ::: "memory");

        const uint8_t* const w_my = (warp < 2) ? w_gate : w_up;
        const int my_r0 = (warp & 1) * 16 + g;
        const int my_r1 = my_r0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
            ((reinterpret_cast<uintptr_t>(w_gate) < blob_lo + 16u) ||
             (reinterpret_cast<uintptr_t>(w_up) < blob_lo + 16u) ||
             (reinterpret_cast<uintptr_t>(w_gate) + (size_t) 32 * row_bytes + 16u > blob_hi) ||
             (reinterpret_cast<uintptr_t>(w_up) + (size_t) 32 * row_bytes + 16u > blob_hi));

        float p0[8][4], p1[8][4], tmp[8][4];

        for (int step = 0; step < 8; ++step) {
            const int kb = kKbOrd[step];
            const int cur = step & 1;

            if (tid < 64) {
                const int tk = tid >> 3;   // 0..7
                const int b8 = tid & 7;    // 0..7
                const int bs = b8 ^ (tk & 7);
                const int tok = s_tok[tk];
                if (tok >= 0) {
                    const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                    s_dx[b8][tk] = __low2half(xb->ds);
                    const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                    const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                    const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                    s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                    if constexpr (kNeedHalfXs) {
                        int u0 = __dp4a(0x01010101, (int) w0, 0);
                        u0 = __dp4a(0x01010101, (int) w1, u0);
                        u0 = __dp4a(0x01010101, (int) w2, u0);
                        u0 = __dp4a(0x01010101, (int) w3, u0);
                        int u1 = __dp4a(0x01010101, (int) w4, 0);
                        u1 = __dp4a(0x01010101, (int) w5, u1);
                        u1 = __dp4a(0x01010101, (int) w6, u1);
                        u1 = __dp4a(0x01010101, (int) w7, u1);
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = (int16_t) u0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = (int16_t) u1;
                    }
                } else {
                    s_dx[b8][tk] = __ushort_as_half(0u);
                    s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kNeedHalfXs) {
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = 0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = 0;
                    }
                }
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == 7), 0)) {
                    w64_tc_edge_fixup<TG, true>(u.sw[cur], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if (step + 1 < 8) {
                w64_tc_cpasync_w64<TG, true>(u.sw[cur ^ 1], w_gate, w_up, row_bytes, kKbOrd[step + 1], tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            const uint8_t* blk0 = u.sw[cur] + (size_t) wr0 * SB_S + o0;
            const uint8_t* blk1 = u.sw[cur] + (size_t) wr1 * SB_S + o1;
            const int16_t* xh_p = kNeedHalfXs ? s_xhalf : nullptr;

            if (step == 0) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p0);
            } else if (step == 1) {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p0);
            } else if (step == 2) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
            } else if (step == 3) {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
#pragma unroll
                for (int b = 0; b < 8; ++b)
#pragma unroll
                    for (int k = 0; k < 4; ++k) p0[b][k] = __fadd_rn(p0[b][k], tmp[b][k]);
            } else if (step == 4) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p1);
            } else if (step == 5) {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p1);
            } else if (step == 6) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
            } else {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
#pragma unroll
                for (int b = 0; b < 8; ++b)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        p0[b][k] = __fadd_rn(p0[b][k], __fadd_rn(p1[b][k], tmp[b][k]));
            }
            __syncthreads();
        }

        // Exact xor 4, 2, 1 reduction over b = 0..7 in registers -> u.epi
        float res[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float s04 = __fadd_rn(p0[0][k], p0[4][k]);
            const float s15 = __fadd_rn(p0[1][k], p0[5][k]);
            const float s26 = __fadd_rn(p0[2][k], p0[6][k]);
            const float s37 = __fadd_rn(p0[3][k], p0[7][k]);
            res[k] = __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
        }

        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < r_cnt) { dst_mat[t0][lr0] = res[0]; dst_mat[t0][lr1] = res[2]; }
        if (t1 < r_cnt) { dst_mat[t1][lr0] = res[1]; dst_mat[t1][lr1] = res[3]; }
        __syncthreads();

        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = ((long long) (r_start + t) * (long long) m_tiles + (long long) m_tile) * 32LL + (long long) lane;
            q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_tok_; (void) total_ntiles_; (void) tile_desc_;
    (void) X_; (void) L; (void) hq_;
    __trap();
#endif
}

// Fast 4-warp = 64-row parallel EXACT 0-ULP Down kernel for Group A (IQ4_XS=23, Q2_K=10, Q3_K=11, Q2_0=42).
// Double-buffered cp.async.cg (12.5-20.5 KiB SMEM -> 4-6 CTAs/SM!), 32-float register accumulators, 0.000000 ULP!
template <int TD>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_down_exact_g8_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_dst_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* STRATA_PDL_RESTRICT out = out_;

    constexpr int SB_B = w64_tc_sb_bytes<TD>();
    constexpr int SB_S = w64_tc_sb_stride<TD>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TD>();
    constexpr bool kNeedHalfXs = (TD == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[2][64 * SB_S];
        alignas(16) float sout[kW64TcExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcExactBN];
    __shared__ alignas(16) int16_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcExactBN) : 1];
    __shared__ int32_t s_dst[kW64TcExactBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int nb_h = 16;
    const size_t row_bytes = (size_t) 2 * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcExactBN) {
            s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        if (blob == nullptr) {
            iq_record_null_expert();
            iq_zero_down_rows(out, ent_dst, (int) L.n_embd, m_tile * 64, 64, r_start, r_start + r_cnt, tid, blockDim.x);
            continue;
        }
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + L.down_off + (size_t) m0 * row_bytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
            ((reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
             (reinterpret_cast<uintptr_t>(w_down) + (size_t) 64 * row_bytes + 16u > blob_hi));

        w64_tc_cpasync_w64<TD, false>(u.sw[0], w_down, nullptr, row_bytes, 0, tid, blob_lo, blob_hi);
        asm volatile("cp.async.commit_group;" ::: "memory");

        float acc_b[8][4];

        for (int kb = 0; kb < 2; ++kb) {
            if (tid < 64) {
                const int tk = tid >> 3;
                const int b8 = tid & 7;
                const int bs = b8 ^ (tk & 7);
                if (tk < r_cnt) {
                    const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                    s_dx[b8][tk] = __low2half(hb->ds);
                    const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                    const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                    const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                    s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                    if constexpr (kNeedHalfXs) {
                        int u0 = __dp4a(0x01010101, (int) w0, 0);
                        u0 = __dp4a(0x01010101, (int) w1, u0);
                        u0 = __dp4a(0x01010101, (int) w2, u0);
                        u0 = __dp4a(0x01010101, (int) w3, u0);
                        int u1 = __dp4a(0x01010101, (int) w4, 0);
                        u1 = __dp4a(0x01010101, (int) w5, u1);
                        u1 = __dp4a(0x01010101, (int) w6, u1);
                        u1 = __dp4a(0x01010101, (int) w7, u1);
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = (int16_t) u0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = (int16_t) u1;
                    }
                } else {
                    s_dx[b8][tk] = __ushort_as_half(0u);
                    s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kNeedHalfXs) {
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = 0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = 0;
                    }
                }
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge, 0)) {
                    w64_tc_edge_fixup<TD, false>(u.sw[kb], w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if (kb == 0) {
                w64_tc_cpasync_w64<TD, false>(u.sw[1], w_down, nullptr, row_bytes, 1, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            const uint8_t* blk0 = u.sw[kb] + (size_t) wr0 * SB_S + o0;
            const uint8_t* blk1 = u.sw[kb] + (size_t) wr1 * SB_S + o1;
            const int16_t* xh_p = kNeedHalfXs ? s_xhalf : nullptr;
            if (kb == 0) {
                w64_tc_mma_sb_exact_g8<TD, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, acc_b);
            } else {
                w64_tc_mma_sb_exact_g8<TD, true, true>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, acc_b);
            }
            __syncthreads();
        }

        float res[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float s04 = __fadd_rn(acc_b[0][k], acc_b[4][k]);
            const float s15 = __fadd_rn(acc_b[1][k], acc_b[5][k]);
            const float s26 = __fadd_rn(acc_b[2][k], acc_b[6][k]);
            const float s37 = __fadd_rn(acc_b[3][k], acc_b[7][k]);
            res[k] = __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
        }

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = res[0]; u.sout[t0][wr1] = res[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = res[1]; u.sout[t1][wr1] = res[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + (size_t) dst_row * (size_t) L.n_embd + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_dst_; (void) total_ntiles_; (void) tile_desc_;
    (void) hq_; (void) L; (void) out_;
    __trap();
#endif
}

// Group B (Q4_K=12, Q5_K=13): exact 1-item (j in 0..3, q4 in 0..3) S27<12/13>::apply via two mma.m16n8k16 calls (BN=8).
