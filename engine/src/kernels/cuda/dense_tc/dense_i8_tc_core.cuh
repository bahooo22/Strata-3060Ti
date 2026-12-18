// dense_tc: core quantized weight-tile x activation-slab INT8 TC evaluator

#pragma once

// ---- Core quantized weight-tile x activation-slab INT8 TC evaluator ----
// Evaluates one 16-row weight tile (rows r0 = r_base + g, r1 = r_base + 8 + g) against NTILES*8 activation columns
// stored in shared memory for a K-chunk of 256 elements (8 block_q8_1s; or fewer on Q8_0/IQ4_NL tail).
template <int GTYPE, int NTILES>
__device__ __forceinline__ void eval_kchunk_tc(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    bool v0, bool v1, int nb_here, int k_blk0,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_dx, const float* __restrict__ s_xs,
    int g, int tig, float (&acc)[NTILES][4], const uint32_t* __restrict__ s_grid = nullptr) {
#if STRATA_DENSE_I8_SM80
    if constexpr (GTYPE == kTypeQ8_0) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* blk0 = w0 + (size_t) (k_blk0 + b) * 34u;
            const uint8_t* blk1 = w1 + (size_t) (k_blk0 + b) * 34u;
            const float dw0 = v0 ? ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? ld_fp16_b2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b];
                const float dx1 = s_dx[t1 * 8 + b];
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 144u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 144u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Load 32 bytes for pair of sub-blocks (2*j = low nibbles, 2*j+1 = high nibbles) ONCE!
            const uint32_t raw0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4)) : 0u;
            const uint32_t raw1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4)) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 176u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 176u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4)) : 0u;
        const uint32_t qh0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 16 + tig * 4)) : 0u;
        const uint32_t qh1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4)) : 0u;
        const uint32_t qh1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 16 + tig * 4)) : 0u;
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4)) : 0u;
            const uint32_t raw1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4)) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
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

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 210u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 210u;
        const float d0_all = v0 ? ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = v0 ? ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t qh1 = v1 ? ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_a = v0 ? ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_b = v0 ? ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                const uint32_t ql1_a = v1 ? ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql1_b = v1 ? ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = v0 ? (d0_all * (float) __ldg(sc0_p + sub)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) __ldg(sc1_p + sub)) : 0.0f;

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b32) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 136u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 136u;
        const float d0_all = v0 ? ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1) : 0.0f;
        const uint16_t sh0 = v0 ? __ldg(reinterpret_cast<const uint16_t*>(blk0 + 2)) : 0u;
        const uint16_t sh1 = v1 ? __ldg(reinterpret_cast<const uint16_t*>(blk1 + 2)) : 0u;
        const uint32_t sl0 = v0 ? ld32_b2(blk0 + 4) : 0u;
        const uint32_t sl1 = v1 ? ld32_b2(blk1 + 4) : 0u;

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

            const uint32_t raw0 = v0 ? ld32_b2(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? ld32_b2(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_NL) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* blk0 = w0 + (size_t) (k_blk0 + b) * 18u;
            const uint8_t* blk1 = w1 + (size_t) (k_blk0 + b) * 18u;
            const float dw0 = v0 ? ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? ld_fp16_b2(blk1) : 0.0f;
            const uint32_t raw0 = v0 ? ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ2_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 84u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 84u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + tig * 4)) : 0u;
            const uint32_t q0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + 16 + tig * 4)) : 0u;
            const uint32_t q1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + tig * 4)) : 0u;
            const uint32_t q1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + 16 + tig * 4)) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t sc0 = v0 ? __ldg(blk0 + 2 * b + h) : 0u;
                    const uint8_t sc1 = v1 ? __ldg(blk1 + 2 * b + h) : 0u;
                    const float ds0 = d0_all * (float) (sc0 & 0x0Fu), ms0 = m0_all * (float) (sc0 >> 4);
                    const float ds1 = d1_all * (float) (sc1 & 0x0Fu), ms1 = m1_all * (float) (sc1 >> 4);
                    const uint32_t a0 = ((h == 0 ? q0_lo : q0_hi) >> shift) & 0x03030303u;
                    const uint32_t a1 = ((h == 0 ? q1_lo : q1_hi) >> shift) & 0x03030303u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][0]));
                        acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][1]));
                        acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][2]));
                        acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][3]));
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ3_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 110u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 110u;
        const float d0_all = v0 ? ld_fp16_b2(blk0 + 108) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1 + 108) : 0.0f;
        const uint32_t hm0_lo = v0 ? ld32_b2(blk0 + tig * 4) : 0u;
        const uint32_t hm0_hi = v0 ? ld32_b2(blk0 + 16 + tig * 4) : 0u;
        const uint32_t hm1_lo = v1 ? ld32_b2(blk1 + tig * 4) : 0u;
        const uint32_t hm1_hi = v1 ? ld32_b2(blk1 + 16 + tig * 4) : 0u;
        uint8_t sc0[12], sc1[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            sc0[i] = v0 ? __ldg(blk0 + 96 + i) : 0u;
            sc1[i] = v1 ? __ldg(blk1 + 96 + i) : 0u;
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0_lo = v0 ? ld32_b2(blk0 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q0_hi = v0 ? ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4) : 0u;
            const uint32_t q1_lo = v1 ? ld32_b2(blk1 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q1_hi = v1 ? ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dw0 = v0 ? (d0_all * (float) decode_q3k_scale(sc0, 2 * b + h)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) decode_q3k_scale(sc1, 2 * b + h)) : 0.0f;
                    const uint32_t ql0 = ((h == 0 ? q0_lo : q0_hi) >> shift) & 0x03030303u;
                    const uint32_t ql1 = ((h == 0 ? q1_lo : q1_hi) >> shift) & 0x03030303u;
                    const uint32_t mh0 = (((h == 0 ? hm0_lo : hm0_hi) >> b) & 0x01010101u) << 2;
                    const uint32_t mh1 = (((h == 0 ? hm1_lo : hm1_hi) >> b) & 0x01010101u) << 2;
                    const uint32_t a0 = (uint32_t) __vsub4((int) (ql0 | mh0), 0x04040404);
                    const uint32_t a1 = (uint32_t) __vsub4((int) (ql1 | mh1), 0x04040404);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ3_XXS) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 98u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 98u;
        const float d0_all = v0 ? (ld_fp16_b2(blk0) * 0.25f) : 0.0f;
        const float d1_all = v1 ? (ld_fp16_b2(blk1) * 0.25f) : 0.0f;
        const uint32_t* grid = s_grid ? s_grid : iq3xxs_grid;
        const int p_lo = tig >> 1;
        const int s_sh = 4 * (tig & 1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t aux0 = v0 ? ld32_b2(blk0 + 66 + 4 * b) : 0u;
            const uint32_t aux1 = v1 ? ld32_b2(blk1 + 66 + 4 * b) : 0u;
            const float dw0 = v0 ? (d0_all * (float) (2u * (aux0 >> 28) + 1u)) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) (2u * (aux1 >> 28) + 1u)) : 0.0f;
            const uint32_t a0 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + tig)],
                                                     ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + 4 + tig)],
                                                     ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + tig)],
                                                     ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + 4 + tig)],
                                                     ksigns_iq2xs[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ3_S) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 110u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 110u;
        const float d0_all = v0 ? ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1) : 0.0f;
        const uint32_t* grid = s_grid ? s_grid : iq3s_grid;
        const int p_lo = tig >> 1;
        const int s_sh = 4 * (tig & 1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t ls0 = v0 ? (1u + 2u * ((__ldg(blk0 + 106 + (b >> 1)) >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            const uint32_t ls1 = v1 ? (1u + 2u * ((__ldg(blk1 + 106 + (b >> 1)) >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            const float dw0 = d0_all * (float) ls0;
            const float dw1 = d1_all * (float) ls1;
            const uint32_t qh0 = v0 ? (uint32_t) __ldg(blk0 + 66 + b) : 0u;
            const uint32_t qh1 = v1 ? (uint32_t) __ldg(blk1 + 66 + b) : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + tig) | (((qh0 >> tig) & 1u) << 8)],
                                                     __ldg(blk0 + 74 + 4 * b + p_lo) >> s_sh) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + 4 + tig) | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                                     __ldg(blk0 + 74 + 4 * b + 2 + p_lo) >> s_sh) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + tig) | (((qh1 >> tig) & 1u) << 8)],
                                                     __ldg(blk1 + 74 + 4 * b + p_lo) >> s_sh) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + 4 + tig) | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                                     __ldg(blk1 + 74 + 4 * b + 2 + p_lo) >> s_sh) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    }
#else
    (void) w0; (void) w1; (void) v0; (void) v1; (void) nb_here; (void) k_blk0;
    (void) s_xq; (void) s_dx; (void) s_xs; (void) g; (void) tig; (void) acc; (void) s_grid;
#endif
}

__device__ __forceinline__ size_t row_bytes_of(int ggml_type, int n_in) {
    switch (ggml_type) {
        case kTypeQ8_0: return (size_t) (n_in / 32) * 34u;
        case kTypeQ2_K: return (size_t) (n_in / 256) * 84u;
        case kTypeQ3_K: return (size_t) (n_in / 256) * 110u;
        case kTypeQ4_K: return (size_t) (n_in / 256) * 144u;
        case kTypeQ5_K: return (size_t) (n_in / 256) * 176u;
        case kTypeQ6_K: return (size_t) (n_in / 256) * 210u;
        case kTypeIQ3_XXS: return (size_t) (n_in / 256) * 98u;
        case kTypeIQ4_NL: return (size_t) (n_in / 32) * 18u;
        case kTypeIQ3_S: return (size_t) (n_in / 256) * 110u;
        case kTypeIQ4_XS: return (size_t) (n_in / 256) * 136u;
        default: return 0;
    }
}

// Byte count of one K<=256 chunk for a single weight row, padded up to a multiple of 4 bytes.
template <int GTYPE>
__device__ __host__ constexpr int chunk_u32_of() {
    if constexpr (GTYPE == kTypeQ8_0) return 68;         // 8 * 34 = 272 B
    else if constexpr (GTYPE == kTypeQ2_K) return 21;    // 84 B
    else if constexpr (GTYPE == kTypeQ3_K) return 28;    // 110 B -> 112 B
    else if constexpr (GTYPE == kTypeQ4_K) return 36;    // 144 B
    else if constexpr (GTYPE == kTypeQ5_K) return 44;    // 176 B
    else if constexpr (GTYPE == kTypeQ6_K) return 53;    // 210 B -> 212 B
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 25; // 98 B -> 100 B
    else if constexpr (GTYPE == kTypeIQ4_NL) return 36;  // 8 * 18 = 144 B
    else if constexpr (GTYPE == kTypeIQ3_S) return 28;   // 110 B -> 112 B
    else return 34;                                      // IQ4_XS: 136 B
}

template <int GTYPE>
__device__ __host__ constexpr size_t chunk_bytes_of() {
    if constexpr (GTYPE == kTypeQ8_0) return 272u;
    else if constexpr (GTYPE == kTypeQ2_K) return 84u;
    else if constexpr (GTYPE == kTypeQ3_K) return 110u;
    else if constexpr (GTYPE == kTypeQ4_K) return 144u;
    else if constexpr (GTYPE == kTypeQ5_K) return 176u;
    else if constexpr (GTYPE == kTypeQ6_K) return 210u;
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 98u;
    else if constexpr (GTYPE == kTypeIQ4_NL) return 144u;
    else if constexpr (GTYPE == kTypeIQ3_S) return 110u;
    else return 136u;
}

// 100%-coalesced warp-wide weight stager: all 32 lanes read contiguous words along each of 16 rows in turn.
template <int GTYPE>
__device__ __forceinline__ void stage_dense_rows16(
    const uint8_t* __restrict__ weights, int r_base, int n_out, size_t rbytes,
    int k_blk0, int nb_here, int lane, uint32_t (&s_w)[16][chunk_u32_of<GTYPE>()]) {
    constexpr int MAX_U32 = chunk_u32_of<GTYPE>();
    const size_t blk_off = (GTYPE == kTypeQ8_0)
                               ? (size_t) k_blk0 * 34u
                               : (size_t) (k_blk0 >> 3) * (GTYPE == kTypeQ4_K ? 144u :
                                                           GTYPE == kTypeQ5_K ? 176u :
                                                           GTYPE == kTypeQ6_K ? 210u : 136u);
    const int n_bytes = (GTYPE == kTypeQ8_0)
                            ? nb_here * 34
                            : (GTYPE == kTypeQ4_K ? 144 :
                               GTYPE == kTypeQ5_K ? 176 :
                               GTYPE == kTypeQ6_K ? 210 : 136);
    const int full_u32 = n_bytes >> 2;
    const bool has_tail2 = (n_bytes & 2) != 0;

#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        if (r_base + rr < n_out) {
            const uint8_t* p = weights + (size_t) (r_base + rr) * rbytes + blk_off;
            if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
                for (int u = lane; u < full_u32; u += 32) s_w[rr][u] = __ldg(p32 + u);
            } else {
                for (int u = lane; u < full_u32; u += 32) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p + u * 4);
                    s_w[rr][u] = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                }
                if (has_tail2 && lane == 0) {
                    s_w[rr][full_u32] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + full_u32 * 4));
                }
            }
        } else {
            for (int u = lane; u < MAX_U32; u += 32) s_w[rr][u] = 0u;
        }
    }
    __syncwarp();
}

// Fast shared-memory byte/half/u32 readers for staged rows in s_w (already 4-byte aligned at row start!).
__device__ __forceinline__ uint32_t smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ float smem_ld_fp16_b2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

template <int GTYPE, int NTILES>
__device__ __forceinline__ void eval_kchunk_tc_smem(
    const uint32_t (&s_w)[16][chunk_u32_of<GTYPE>()],
    bool v0, bool v1, int nb_here,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_dx, const float* __restrict__ s_xs,
    int g, int tig, float (&acc)[NTILES][4]) {
#if STRATA_DENSE_I8_SM80
    const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);

    if constexpr (GTYPE == kTypeQ8_0) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* p0 = blk0 + b * 34;
            const uint8_t* p1 = blk1 + b * 34;
            const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
            const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
            const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b];
                const float dx1 = s_dx[t1 * 8 + b];
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
        const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
        const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
        const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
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

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_a = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_b = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                const uint32_t ql1_a = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql1_b = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b32) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
        const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
        const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
        const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
        const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

            const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    }
#else
    (void) s_w; (void) v0; (void) v1; (void) nb_here;
    (void) s_xq; (void) s_dx; (void) s_xs; (void) g; (void) tig; (void) acc;
#endif
}

