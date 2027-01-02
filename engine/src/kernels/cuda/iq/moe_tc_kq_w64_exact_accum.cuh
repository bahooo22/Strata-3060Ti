// iq: moe_tc_kq_w64_exact_accum.cuh - w64_tc_exact_q45k_accum

#pragma once

template <int GTYPE>
__device__ __forceinline__ void w64_tc_exact_q45k_accum(
    const uint8_t* blk0, const uint8_t* blk1, int j, int q4,
    const uint32_t* xq0_lo, const uint32_t* xq0_hi,
    const uint32_t* xq1_lo, const uint32_t* xq1_hi,
    const __half* dx0_p, const __half* dx1_p,
    const int16_t* xs0_p, const int16_t* xs1_p,
    int g, int tig,
    float (&dst)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(blk0));
    const float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(blk1));
    uint8_t s0a, m0a, s0b, m0b, s1a, m1a, s1b, m1b;
    w64_tc_decode_k4_sc_u8(blk0 + 4, 2 * j + 0, s0a, m0a);
    w64_tc_decode_k4_sc_u8(blk0 + 4, 2 * j + 1, s0b, m0b);
    w64_tc_decode_k4_sc_u8(blk1 + 4, 2 * j + 0, s1a, m1a);
    w64_tc_decode_k4_sc_u8(blk1 + 4, 2 * j + 1, s1b, m1b);

    constexpr int kQsOff = (GTYPE == kW64TcQ5K) ? 48 : 16;
    uint32_t a0_0 = 0u, a1_0 = 0u, a0_1 = 0u, a1_1 = 0u;
    if (tig < 2) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk0 + kQsOff + 32 * j + tig * 16 + q4 * 4);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk1 + kQsOff + 32 * j + tig * 16 + q4 * 4);
        a0_0 = raw0 & 0x0F0F0F0Fu;
        a1_0 = raw1 & 0x0F0F0F0Fu;
        a0_1 = (raw0 >> 4) & 0x0F0F0F0Fu;
        a1_1 = (raw1 >> 4) & 0x0F0F0F0Fu;
        if constexpr (GTYPE == kW64TcQ5K) {
            const uint32_t qh0 = (*reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 16 + q4 * 4)) >> (2 * j);
            const uint32_t qh1 = (*reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 16 + q4 * 4)) >> (2 * j);
            a0_0 |= (qh0 << 4) & 0x10101010u;
            a1_0 |= (qh1 << 4) & 0x10101010u;
            a0_1 |= ((qh0 >> 1) << 4) & 0x10101010u;
            a1_1 |= ((qh1 >> 1) << 4) & 0x10101010u;
        }
    }

    const uint32_t b0_0 = (tig == 0) ? xq0_lo[g * 4 + q4] : ((tig == 1) ? xq0_hi[g * 4 + q4] : 0u);
    const uint32_t b0_1 = (tig == 0) ? xq1_lo[g * 4 + q4] : ((tig == 1) ? xq1_hi[g * 4 + q4] : 0u);
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
    w64_tc_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
    w64_tc_mma_m16n8k16(d1, a0_1, a1_1, b0_1);
    const int t0 = 2 * tig;
    const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(dx0_p + t0));
    const float2 dx1 = __half22float2(*reinterpret_cast<const __half2*>(dx1_p + t0));
    const int u0x = (int) xs0_p[t0], u0y = (int) xs0_p[t0 + 1];
    const int u1x = (int) xs1_p[t0], u1y = (int) xs1_p[t0 + 1];
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * (float) (d0[0] * (int) s0a);
        sm += dx0.x * (float) (u0x * (int) m0a);
        sd += dx1.x * (float) (d1[0] * (int) s0b);
        sm += dx1.x * (float) (u1x * (int) m0b);
        dst[0] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * (float) (d0[1] * (int) s0a);
        sm += dx0.y * (float) (u0y * (int) m0a);
        sd += dx1.y * (float) (d1[1] * (int) s0b);
        sm += dx1.y * (float) (u1y * (int) m0b);
        dst[1] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * (float) (d0[2] * (int) s1a);
        sm += dx0.x * (float) (u0x * (int) m1a);
        sd += dx1.x * (float) (d1[2] * (int) s1b);
        sm += dx1.x * (float) (u1x * (int) m1b);
        dst[2] += dm1.x * sd - dm1.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * (float) (d0[3] * (int) s1a);
        sm += dx0.y * (float) (u0y * (int) m1a);
        sd += dx1.y * (float) (d1[3] * (int) s1b);
        sm += dx1.y * (float) (u1y * (int) m1b);
        dst[3] += dm1.x * sd - dm1.y * sm;
    }
#else
    (void) blk0; (void) blk1; (void) j; (void) q4;
    (void) xq0_lo; (void) xq0_hi; (void) xq1_lo; (void) xq1_hi;
    (void) dx0_p; (void) dx1_p; (void) xs0_p; (void) xs1_p;
    (void) g; (void) tig; (void) dst;
#endif
}

// Group C (Q6_K=14): exact 1-item (iqs in 0..31) Split<14>::apply via two mma.m16n8k16 calls (BN=8).
__device__ __forceinline__ void w64_tc_exact_q6k_accum(
    const uint8_t* blk0, const uint8_t* blk1, int iqs,
    const uint32_t* xq0_lo, const uint32_t* xq0_hi,
    const uint32_t* xq1_lo, const uint32_t* xq1_hi,
    const __half* dx0_p, const __half* dx1_p,
    int g, int tig,
    float (&dst)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    const float d0_all = w64_tc_smem_fp16_b2(blk0 + 208);
    const float d1_all = w64_tc_smem_fp16_b2(blk1 + 208);
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
    const int sc0a = (int) sc0_p[0], sc0b = (int) sc0_p[4];
    const int sc1a = (int) sc1_p[0], sc1b = (int) sc1_p[4];

    uint32_t a0_0 = 0u, a1_0 = 0u, a0_1 = 0u, a1_1 = 0u;
    if (tig == 0) {
        const uint32_t vl0 = w64_tc_smem_ld32_b2(blk0 + 4 * iqs);
        const uint32_t vh0 = w64_tc_smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
        const uint32_t vl1 = w64_tc_smem_ld32_b2(blk1 + 4 * iqs);
        const uint32_t vh1 = w64_tc_smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
        a0_0 = (uint32_t) __vsubss4((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)), 0x20202020);
        a0_1 = (uint32_t) __vsubss4((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)), 0x20202020);
        a1_0 = (uint32_t) __vsubss4((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)), 0x20202020);
        a1_1 = (uint32_t) __vsubss4((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)), 0x20202020);
    }
    const uint32_t* x0_src = (w8 < 4) ? xq0_lo : xq0_hi;
    const uint32_t* x1_src = (w8 < 4) ? xq1_lo : xq1_hi;
    const int w4 = w8 & 3;

    const uint32_t b0_0 = (tig == 0) ? x0_src[g * 4 + w4] : 0u;
    const uint32_t b0_1 = (tig == 0) ? x1_src[g * 4 + w4] : 0u;
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
    w64_tc_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
    w64_tc_mma_m16n8k16(d1, a0_1, a1_1, b0_1);
    const int t0 = 2 * tig;
    const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(dx0_p + t0));
    const float2 dx1 = __half22float2(*reinterpret_cast<const __half2*>(dx1_p + t0));
    {
        float sf = 0.0f;
        sf += dx0.x * (float) (d0[0] * sc0a);
        sf += dx1.x * (float) (d1[0] * sc0b);
        dst[0] += d0_all * sf;
    }
    {
        float sf = 0.0f;
        sf += dx0.y * (float) (d0[1] * sc0a);
        sf += dx1.y * (float) (d1[1] * sc0b);
        dst[1] += d0_all * sf;
    }
    {
        float sf = 0.0f;
        sf += dx0.x * (float) (d0[2] * sc1a);
        sf += dx1.x * (float) (d1[2] * sc1b);
        dst[2] += d1_all * sf;
    }
    {
        float sf = 0.0f;
        sf += dx0.y * (float) (d0[3] * sc1a);
        sf += dx1.y * (float) (d1[3] * sc1b);
        dst[3] += d1_all * sf;
    }
#else
    (void) blk0; (void) blk1; (void) iqs;
    (void) xq0_lo; (void) xq0_hi; (void) xq1_lo; (void) xq1_hi;
    (void) dx0_p; (void) dx1_p; (void) g; (void) tig; (void) dst;
#endif
}

// Stage 1 (EXACT 0-ULP, Group B/C: Q4_K=12, Q5_K=13, Q6_K=14): Fused GU + SwiGLU + Q8_1 (K=2048, BN=8).
template <int TG>
__global__ void __launch_bounds__(128, 3) moe_tc_kq_gu_exact_kernel(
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
    constexpr bool kGroupB = (TG == kW64TcQ4K || TG == kW64TcQ5K);
    constexpr bool kGroupC = !kGroupB;

    __shared__ alignas(16) uint8_t s_w[16 * 8 * SB_S];
    __shared__ struct {
        float gate[kW64TcExactBN][32];
        float up[kW64TcExactBN][32];
    } s_epi;
    __shared__ union {
        struct {
            alignas(16) uint4 xq4[kGroupB ? 8 : 1][kGroupB ? 2 : 1][kGroupB ? 2 : 1][kGroupB ? kW64TcExactBN : 1];
            alignas(16) __half dx[kGroupB ? 8 : 1][kGroupB ? 2 : 1][kGroupB ? kW64TcExactBN : 1];
            alignas(16) int16_t xsum8[kGroupB ? 8 : 1][kGroupB ? 2 : 1][kGroupB ? 4 : 1][kGroupB ? kW64TcExactBN : 1];
        } g16;
        struct {
            alignas(16) uint4 xq4[kGroupC ? 4 : 1][kGroupC ? 4 : 1][kGroupC ? 2 : 1][kGroupC ? kW64TcExactBN : 1];
            alignas(16) __half dx[kGroupC ? 4 : 1][kGroupC ? 4 : 1][kGroupC ? kW64TcExactBN : 1];
        } g64;
        float red[4][kW64TcExactBN][16];
    } u_x;
    __shared__ int32_t s_tok[kW64TcExactBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);
    const int nb_x = 64;
    const size_t row_bytes = (size_t) 8 * (size_t) SB_B;
    constexpr int kTree4[4] = {0, 2, 1, 3};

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

        for (int pass = 0; pass < 4; ++pass) {
            const bool is_up = (pass >= 2);
            const int r_sub = (pass & 1) * 16;
            const uint8_t* const w_base = blob + (is_up ? L.up_off : (size_t) 0) + (size_t) (m0 + r_sub) * row_bytes;
            const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_base + (size_t) g * row_bytes) & 15u) : 0;
            const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_base + (size_t) (g + 8) * row_bytes) & 15u) : 0;
            [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
                ((reinterpret_cast<uintptr_t>(w_base) < blob_lo + 16u) ||
                 (reinterpret_cast<uintptr_t>(w_base) + (size_t) 16 * row_bytes + 16u > blob_hi));

            w64_tc_cpasync_w16_8sb<TG>(s_w, w_base, row_bytes, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");

            auto blk_ptr = [&](int sr, int kb, int off_b) -> const uint8_t* {
                const int o = kUnaligned ? ((off_b + kb * (SB_B & 15)) & 15) : 0;
                return s_w + (size_t) (sr * 8 + kb) * (size_t) SB_S + o;
            };

            float w_res[4] = {0.f, 0.f, 0.f, 0.f};

            if constexpr (kGroupB) {
                const int my_q4 = kTree4[warp];
                float v_tmp[4], v_p0[4];
                for (int ji = 0; ji < 4; ++ji) {
                    const int j = kTree4[ji];
                    // 8 tokens x 8 kb x 2 bl = 128 blocks -> 1 block per thread!
                    const int tk = tid >> 4;
                    const int kb = (tid >> 1) & 7;
                    const int bl = tid & 1;
                    const int tok = s_tok[tk];
                    if (tok >= 0) {
                        const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + (2 * j + bl);
                        u_x.g16.dx[kb][bl][tk] = __low2half(xb->ds);
                        const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                        const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                        const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                        u_x.g16.xq4[kb][bl][0][tk] = make_uint4(w0, w1, w2, w3);
                        u_x.g16.xq4[kb][bl][1][tk] = make_uint4(w4, w5, w6, w7);
                        u_x.g16.xsum8[kb][bl][0][tk] = (int16_t) __dp4a(0x01010101, (int) w4, __dp4a(0x01010101, (int) w0, 0));
                        u_x.g16.xsum8[kb][bl][1][tk] = (int16_t) __dp4a(0x01010101, (int) w5, __dp4a(0x01010101, (int) w1, 0));
                        u_x.g16.xsum8[kb][bl][2][tk] = (int16_t) __dp4a(0x01010101, (int) w6, __dp4a(0x01010101, (int) w2, 0));
                        u_x.g16.xsum8[kb][bl][3][tk] = (int16_t) __dp4a(0x01010101, (int) w7, __dp4a(0x01010101, (int) w3, 0));
                    } else {
                        u_x.g16.dx[kb][bl][tk] = __ushort_as_half(0u);
                        u_x.g16.xq4[kb][bl][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                        u_x.g16.xq4[kb][bl][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                        u_x.g16.xsum8[kb][bl][0][tk] = 0; u_x.g16.xsum8[kb][bl][1][tk] = 0;
                        u_x.g16.xsum8[kb][bl][2][tk] = 0; u_x.g16.xsum8[kb][bl][3][tk] = 0;
                    }
                    if (ji == 0) {
                        asm volatile("cp.async.wait_group 0;" ::: "memory");
                    }
                    __syncthreads();

                    float ev[4] = {0.f, 0.f, 0.f, 0.f};
                    float od[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int kb_i = 0; kb_i < 8; kb_i += 2) {
                        w64_tc_exact_q45k_accum<TG>(
                            blk_ptr(g, kb_i, 0), blk_ptr(g + 8, kb_i, 0), j, my_q4,
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][0][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][0][1]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][1][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][1][1]),
                            u_x.g16.dx[kb_i][0], u_x.g16.dx[kb_i][1],
                            u_x.g16.xsum8[kb_i][0][my_q4], u_x.g16.xsum8[kb_i][1][my_q4],
                            g, tig, ev);
                        w64_tc_exact_q45k_accum<TG>(
                            blk_ptr(g, kb_i + 1, 0), blk_ptr(g + 8, kb_i + 1, 0), j, my_q4,
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][0][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][0][1]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][1][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][1][1]),
                            u_x.g16.dx[kb_i + 1][0], u_x.g16.dx[kb_i + 1][1],
                            u_x.g16.xsum8[kb_i + 1][0][my_q4], u_x.g16.xsum8[kb_i + 1][1][my_q4],
                            g, tig, od);
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float vj = __fadd_rn(ev[k], od[k]);
                        if (ji == 0 || ji == 2) v_tmp[k] = vj;
                        else if (ji == 1) v_p0[k] = __fadd_rn(v_tmp[k], vj);
                        else w_res[k] = __fadd_rn(v_p0[k], __fadd_rn(v_tmp[k], vj));
                    }
                    __syncthreads();
                }
            } else {
                const int w8_lo = kTree4[warp];
                const int w8_hi = w8_lo + 4;
                float va0[4], vb0[4];
                for (int qhalf = 0; qhalf < 2; ++qhalf) {
                    float sal[4] = {0.f, 0.f, 0.f, 0.f};
                    float sah[4] = {0.f, 0.f, 0.f, 0.f};
                    float sbl[4] = {0.f, 0.f, 0.f, 0.f};
                    float sbh[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int kb_h = 0; kb_h < 2; ++kb_h) {
                        const int kb_base = kb_h * 4;
                        // 8 tokens x 4 kbl x 4 s4 = 128 blocks -> 1 block per thread!
                        const int tk = tid >> 4;
                        const int kbl = (tid >> 2) & 3;
                        const int s4 = tid & 3;
                        const int tok = s_tok[tk];
                        if (tok >= 0) {
                            const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + (kb_base + kbl) * 8 + (s4 * 2 + qhalf);
                            u_x.g64.dx[kbl][s4][tk] = __low2half(xb->ds);
                            const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                            u_x.g64.xq4[kbl][s4][0][tk] = make_uint4(sq[0], sq[1], sq[2], sq[3]);
                            u_x.g64.xq4[kbl][s4][1][tk] = make_uint4(sq[4], sq[5], sq[6], sq[7]);
                        } else {
                            u_x.g64.dx[kbl][s4][tk] = __ushort_as_half(0u);
                            u_x.g64.xq4[kbl][s4][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                            u_x.g64.xq4[kbl][s4][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                        }
                        if (qhalf == 0 && kb_h == 0) {
                            asm volatile("cp.async.wait_group 0;" ::: "memory");
                            if (__builtin_expect(tile_has_edge, 0)) {
                                w64_tc_edge_fixup_w16_8sb<TG>(s_w, w_base, row_bytes, tid, blob_lo, blob_hi);
                            }
                        }
                        __syncthreads();
                        for (int kbl_i = 0; kbl_i < 4; ++kbl_i) {
                            const int kb = kb_base + kbl_i;
                            const uint8_t* p0 = blk_ptr(g, kb, off0_base);
                            const uint8_t* p1 = blk_ptr(g + 8, kb, off1_base);
                            const uint32_t* x0l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][0][0]);
                            const uint32_t* x0h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][0][1]);
                            const uint32_t* x1l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][1][0]);
                            const uint32_t* x1h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][1][1]);
                            const uint32_t* x2l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][2][0]);
                            const uint32_t* x2h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][2][1]);
                            const uint32_t* x3l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][3][0]);
                            const uint32_t* x3h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][3][1]);
                            w64_tc_exact_q6k_accum(p0, p1, qhalf * 8 + w8_lo,      x0l, x0h, x1l, x1h, u_x.g64.dx[kbl_i][0], u_x.g64.dx[kbl_i][1], g, tig, sal);
                            w64_tc_exact_q6k_accum(p0, p1, 16 + qhalf * 8 + w8_lo, x2l, x2h, x3l, x3h, u_x.g64.dx[kbl_i][2], u_x.g64.dx[kbl_i][3], g, tig, sah);
                            w64_tc_exact_q6k_accum(p0, p1, qhalf * 8 + w8_hi,      x0l, x0h, x1l, x1h, u_x.g64.dx[kbl_i][0], u_x.g64.dx[kbl_i][1], g, tig, sbl);
                            w64_tc_exact_q6k_accum(p0, p1, 16 + qhalf * 8 + w8_hi, x2l, x2h, x3l, x3h, u_x.g64.dx[kbl_i][2], u_x.g64.dx[kbl_i][3], g, tig, sbh);
                        }
                        __syncthreads();
                    }
                    if (qhalf == 0) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            va0[k] = __fadd_rn(sal[k], sah[k]);
                            vb0[k] = __fadd_rn(sbl[k], sbh[k]);
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float ua = __fadd_rn(va0[k], __fadd_rn(sal[k], sah[k]));
                            const float ub = __fadd_rn(vb0[k], __fadd_rn(sbl[k], sbh[k]));
                            w_res[k] = __fadd_rn(ua, ub);
                        }
                    }
                }
            }

            const int t0 = 2 * tig, t1 = t0 + 1;
            if (t0 < r_cnt) { u_x.red[warp][t0][g] = w_res[0]; u_x.red[warp][t0][g + 8] = w_res[2]; }
            if (t1 < r_cnt) { u_x.red[warp][t1][g] = w_res[1]; u_x.red[warp][t1][g + 8] = w_res[3]; }
            __syncthreads();

            float (*dst_mat)[32] = is_up ? s_epi.up : s_epi.gate;
            const int tot_el = r_cnt * 16;
            if (tid < tot_el) {
                const int tk = tid >> 4;
                const int lr = tid & 15;
                const float p01 = __fadd_rn(u_x.red[0][tk][lr], u_x.red[1][tk][lr]);
                const float p23 = __fadd_rn(u_x.red[2][tk][lr], u_x.red[3][tk][lr]);
                dst_mat[tk][r_sub + lr] = __fadd_rn(p01, p23);
            }
            __syncthreads();
        }

        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = s_epi.gate[t][lane];
            const float uu = s_epi.up[t][lane];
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

// Stage 2 (EXACT 0-ULP, Group B/C: Q4_K=12, Q5_K=13, Q6_K=14): Lock-free Down projection (K=512, BN=8, 4-warp = 64 rows).
