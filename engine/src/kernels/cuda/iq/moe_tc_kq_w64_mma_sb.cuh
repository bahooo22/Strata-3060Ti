// iq: moe_tc_kq_w64_mma_sb.cuh - w64_tc_mma_sb helpers

#pragma once

template <int GTYPE>
__device__ __forceinline__ void w64_tc_mma_sb(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (*s_dx)[kW64TcBN], const float* s_xs,
    const int32_t* s_xhalf,
    int g, int tig, int r_cnt,
    float (&acc)[2][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const bool has_nt1 = (r_cnt > 8);
    if constexpr (GTYPE == kW64TcQ2K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 80);
        const float m0_all = w64_tc_smem_fp16_b2(blk0 + 82);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 80);
        const float m1_all = w64_tc_smem_fp16_b2(blk1 + 82);
        const uint8_t* sc0_p = blk0;
        const uint8_t* sc1_p = blk1;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(qs0_p + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(qs0_p + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(qs1_p + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(qs1_p + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const uint8_t c0_lo = sc0_p[2 * b + 0], c0_hi = sc0_p[2 * b + 1];
                const uint8_t c1_lo = sc1_p[2 * b + 0], c1_hi = sc1_p[2 * b + 1];
                const uint32_t a0 = w64_tc_fold2(raw0_lo >> shift, c0_lo);
                const uint32_t a2 = w64_tc_fold2(raw0_hi >> shift, c0_hi);
                const uint32_t a1 = w64_tc_fold2(raw1_lo >> shift, c1_lo);
                const uint32_t a3 = w64_tc_fold2(raw1_hi >> shift, c1_hi);
                const int m0_lo = (int) (c0_lo >> 4), m0_hi = (int) (c0_hi >> 4);
                const int m1_lo = (int) (c1_lo >> 4), m1_hi = (int) (c1_hi >> 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const int u0_x = s_xhalf[(b * 2 + 0) * kW64TcBN + t0];
                    const int u1_x = s_xhalf[(b * 2 + 1) * kW64TcBN + t0];
                    const int u0_y = s_xhalf[(b * 2 + 0) * kW64TcBN + t0 + 1];
                    const int u1_y = s_xhalf[(b * 2 + 1) * kW64TcBN + t0 + 1];
                    acc[0][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (m0_lo * u0_x + m0_hi * u1_x));
                    acc[0][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (m0_lo * u0_y + m0_hi * u1_y));
                    acc[0][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (m1_lo * u0_x + m1_hi * u1_x));
                    acc[0][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (m1_lo * u0_y + m1_hi * u1_y));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const int u0_x = s_xhalf[(b * 2 + 0) * kW64TcBN + t0];
                    const int u1_x = s_xhalf[(b * 2 + 1) * kW64TcBN + t0];
                    const int u0_y = s_xhalf[(b * 2 + 0) * kW64TcBN + t0 + 1];
                    const int u1_y = s_xhalf[(b * 2 + 1) * kW64TcBN + t0 + 1];
                    acc[1][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (m0_lo * u0_x + m0_hi * u1_x));
                    acc[1][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (m0_lo * u0_y + m0_hi * u1_y));
                    acc[1][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (m1_lo * u0_x + m1_hi * u1_x));
                    acc[1][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (m1_lo * u0_y + m1_hi * u1_y));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ3K) {
        const float d0_all = -w64_tc_smem_fp16_b2(blk0 + 108);
        const float d1_all = -w64_tc_smem_fp16_b2(blk1 + 108);
        const uint8_t* sc0_p = blk0 + 96;
        const uint8_t* sc1_p = blk1 + 96;
        const uint32_t hm0_lo = w64_tc_smem_ld32_b2(blk0 + tig * 4);
        const uint32_t hm0_hi = w64_tc_smem_ld32_b2(blk0 + 16 + tig * 4);
        const uint32_t hm1_lo = w64_tc_smem_ld32_b2(blk1 + tig * 4);
        const uint32_t hm1_hi = w64_tc_smem_ld32_b2(blk1 + 16 + tig * 4);
        const uint8_t* qs0_p = blk0 + 32;
        const uint8_t* qs1_p = blk1 + 32;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(qs0_p + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(qs0_p + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(qs1_p + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(qs1_p + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const int s0_lo = q3_k_scale_at(sc0_p, 2 * b + 0);
                const int s0_hi = q3_k_scale_at(sc0_p, 2 * b + 1);
                const int s1_lo = q3_k_scale_at(sc1_p, 2 * b + 0);
                const int s1_hi = q3_k_scale_at(sc1_p, 2 * b + 1);
                const uint32_t r0_lo = ((raw0_lo >> shift) & 0x03030303u) | (((hm0_lo >> b) & 0x01010101u) << 2);
                const uint32_t r0_hi = ((raw0_hi >> shift) & 0x03030303u) | (((hm0_hi >> b) & 0x01010101u) << 2);
                const uint32_t r1_lo = ((raw1_lo >> shift) & 0x03030303u) | (((hm1_lo >> b) & 0x01010101u) << 2);
                const uint32_t r1_hi = ((raw1_hi >> shift) & 0x03030303u) | (((hm1_hi >> b) & 0x01010101u) << 2);
                const uint32_t a0 = w64_tc_fold3(r0_lo, s0_lo);
                const uint32_t a2 = w64_tc_fold3(r0_hi, s0_hi);
                const uint32_t a1 = w64_tc_fold3(r1_lo, s1_lo);
                const uint32_t a3 = w64_tc_fold3(r1_hi, s1_hi);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[0][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[0][0]);
                    acc[0][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[0][1]);
                    acc[0][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[0][2]);
                    acc[0][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[0][3]);
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[1][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[1][0]);
                    acc[1][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[1][1]);
                    acc[1][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[1][2]);
                    acc[1][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[1][3]);
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcIQ4XS) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0);
        const float d1_all = w64_tc_smem_fp16_b2(blk1);
        const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
        const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
        const uint8_t* sl0 = blk0 + 4;
        const uint8_t* sl1 = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 8;
        const uint8_t* qs1_p = blk1 + 8;
#pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            const int ls0 = ((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4);
            const int ls1 = ((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4);
            const float dl0 = d0_all * (float) (ls0 - 32);
            const float dl1 = d1_all * (float) (ls1 - 32);
            const uint32_t raw0 = w64_tc_smem_ld32_b2(qs0_p + 16 * b + tig * 4);
            const uint32_t raw1 = w64_tc_smem_ld32_b2(qs1_p + 16 * b + tig * 4);
            const int2 v0 = get_int_from_table_16((int) raw0, kvalues_iq4nl);
            const int2 v1 = get_int_from_table_16((int) raw1, kvalues_iq4nl);
            const uint32_t a0 = (uint32_t) v0.x, a2 = (uint32_t) v0.y;
            const uint32_t a1 = (uint32_t) v1.x, a3 = (uint32_t) v1.y;
            const int bs = b ^ g;

            {
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = 2 * tig;
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                acc[0][0] = fmaf(dl0 * dx01.x, (float) d[0], acc[0][0]);
                acc[0][1] = fmaf(dl0 * dx01.y, (float) d[1], acc[0][1]);
                acc[0][2] = fmaf(dl1 * dx01.x, (float) d[2], acc[0][2]);
                acc[0][3] = fmaf(dl1 * dx01.y, (float) d[3], acc[0][3]);
            }
            if (has_nt1) {
                const int tg = 8 + g;
                const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = 8 + 2 * tig;
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                acc[1][0] = fmaf(dl0 * dx01.x, (float) d[0], acc[1][0]);
                acc[1][1] = fmaf(dl0 * dx01.y, (float) d[1], acc[1][1]);
                acc[1][2] = fmaf(dl1 * dx01.x, (float) d[2], acc[1][2]);
                acc[1][3] = fmaf(dl1 * dx01.y, (float) d[3], acc[1][3]);
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2_0) {
#pragma unroll 1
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

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[0][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[0][0]);
                    acc[0][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[0][1]);
                    acc[0][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[0][2]);
                    acc[0][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[0][3]);
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[1][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[1][0]);
                    acc[1][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[1][1]);
                    acc[1][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[1][2]);
                    acc[1][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[1][3]);
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ4K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ5K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4);
        const uint32_t qh0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4);
        const uint32_t qh1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4);
        const uint32_t qh1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4);
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ6K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 208);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 208);
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
#pragma unroll 1
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = w64_tc_smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t qh1 = w64_tc_smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t ql0_a = w64_tc_smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4);
                const uint32_t ql0_b = w64_tc_smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4);
                const uint32_t ql1_a = w64_tc_smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4);
                const uint32_t ql1_b = w64_tc_smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4);
#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int b32 = 4 * n + qid;
                    const int sub = 2 * b32 + half16;
                    const float dw0 = d0_all * (float) sc0_p[sub];
                    const float dw1 = d1_all * (float) sc1_p[sub];

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const int col = (half16 << 3) | (b32 ^ g);

                    {
                        const uint32_t b0 = s_xq32[(g * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[0][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[0][0]);
                        acc[0][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[0][1]);
                        acc[0][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[0][2]);
                        acc[0][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[0][3]);
                    }
                    if (has_nt1) {
                        const int tg = 8 + g;
                        const uint32_t b0 = s_xq32[(tg * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[1][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[1][0]);
                        acc[1][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[1][1]);
                        acc[1][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[1][2]);
                        acc[1][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[1][3]);
                    }
                }
            }
        }
    }
#else
    (void) blk0; (void) blk1; (void) s_xq32; (void) s_dx; (void) s_xs; (void) s_xhalf;
    (void) g; (void) tig; (void) r_cnt; (void) acc;
#endif
}

// 128-bit L2-coherent cp.async.cg weight stager for 64 rows (32 rows each from base0/base1 when split, or 64 from base0)
// x 1 K-quant super-block into SMEM `s_w[64][SB_STRIDE]`.
template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_cpasync_w64(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    constexpr bool kUnaligned = w64_tc_is_unaligned<GTYPE>();
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;          // 0..7
    const int hl = tid & 15;          // 0..15
    if (hl < SEGS) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            if constexpr (kUnaligned) {
                const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) hl * 16u;
                const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            } else {
                const uintptr_t addr = raw + (size_t) hl * 16u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
#else
    (void) s_w; (void) w_base0; (void) w_base1; (void) row_bytes; (void) kb; (void) tid;
    (void) blob_lo; (void) blob_hi;
#endif
}

template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_edge_fixup(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < SEGS) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) hl * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + (size_t) SB_B) ? (addr + 16u) : (raw + (size_t) SB_B);
                uint8_t* dst = s_w + (size_t) sr * SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

// Stage 1: Fused GU + SwiGLU + Q8_1 quantization (32 gate + 32 up rows x <=16 tokens per tile, 128 threads/CTA).
// Double-buffers weights via cp.async.cg for Q4_K/Q5_K (23.4/27.5 KiB SMEM); single-buffers Q6_K (18.8 KiB SMEM).
