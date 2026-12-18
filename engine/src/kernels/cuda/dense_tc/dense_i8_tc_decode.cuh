// dense_tc: decode / verify kernels - ksplit, legacy, wide, Q8_0 TC, Q6_K cp.async

#pragma once

// ---- High-Occupancy 8-Warp K-Split Decode / Verify Kernel: 16 output rows x (NTILES*8) tokens per 256-thread CTA ----
// All 8 warps cooperate on ONE 16-row tile per K=256 superblock:
//   - Load phase: each warp loads ONLY 2 rows coalesced into shared s_w[16][U32] (~3.4 KB total for the whole CTA!),
//     while cooperatively loading T*8 activation blocks into s_xq (~2.0 KB). Total smem ~6-9 KB -> 6+ CTAs/SM = 48 warps/SM!
//   - Compute phase: warp w (0..7) owns sub-block b = w (32 elements of the 256-elem superblock), executing just ONE
//     mma.m16n8k32.s8 (or two m16n8k16 for Q6_K) per 8-token tile!
//   - Epilogue: single warp-reduction across the 8 warps at the very end of the K loop!
template <int GTYPE, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_decode_ksplit_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int MAX_T = NTILES * 8;
    constexpr int MAX_U32 = chunk_u32_of<GTYPE>();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> sub-block b = warp within each K=256 chunk!
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int t_off = (int) blockIdx.y * MAX_T;
    if (t_off >= T) return;
    xq += (size_t) t_off * (size_t) nb32;
    y += (size_t) t_off * (size_t) n_out;
    T = min(MAX_T, T - t_off);
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    constexpr size_t kChunkBytes = chunk_bytes_of<GTYPE>();
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xs[kNeedXs ? (MAX_T * 8 * kXsMul) : 1];
    __shared__ alignas(16) uint32_t s_w[16][MAX_U32];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, 256);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        const int n_bytes = (GTYPE == kTypeQ8_0) ? (nb_here * 34) :
                            (GTYPE == kTypeIQ4_NL) ? (nb_here * 18) : (int) kChunkBytes;
        const int full_u32 = n_bytes >> 2;
        const bool has_tail2 = (n_bytes & 2) != 0;
        const size_t blk_off = (GTYPE == kTypeQ8_0) ? ((size_t) k_blk0 * 34u) :
                               (GTYPE == kTypeIQ4_NL) ? ((size_t) k_blk0 * 18u) :
                               ((size_t) (k_blk0 >> 3) * kChunkBytes);

        // 256 threads load <= 128 activation blocks (at most 1 block per 2 threads -> 1 cycle!).
        if (tid < MAX_T * 8) {
            const int t = tid >> 3;
            const int b = tid & 7;
            if (t < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[tid] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[tid * 2 + 0] = dx * (float) qsum0;
                        s_xs[tid * 2 + 1] = dx * (float) qsum1;
                    } else {
                        s_xs[tid] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[tid] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    s_xs[tid * 2 + 0] = 0.0f;
                    s_xs[tid * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[tid] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 8 warps cooperatively load 16 weight rows (ONLY 2 rows per warp, 100% coalesced 128B transactions!).
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            if (r_base + lr < n_out) {
                const uint8_t* p = weights + (size_t) (r_base + lr) * rbytes + blk_off;
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
                    for (int u = lane; u < full_u32; u += 32) s_w[lr][u] = __ldg(p32 + u);
                } else {
                    const bool al4 = (((uintptr_t) p & 3u) == 0u);
                    for (int u = lane; u < full_u32; u += 32) {
                        if (al4) {
                            s_w[lr][u] = __ldg(reinterpret_cast<const uint32_t*>(p) + u);
                        } else {
                            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p + u * 4);
                            s_w[lr][u] = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                        }
                    }
                    if (has_tail2 && lane == 0) {
                        s_w[lr][full_u32] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + full_u32 * 4));
                    }
                }
            }
        }
        __syncthreads();

        // Each warp w (0..7) evaluates ONLY sub-block b = warp (32 elements)!
        const int b = warp;
        if (b < nb_here) {
            if constexpr (GTYPE == kTypeQ8_0) {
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
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ4_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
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
            } else if constexpr (GTYPE == kTypeQ5_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
                const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
                const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
                const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t q4_0l = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t q4_0h = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t q4_1l = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t q4_1h = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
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
            } else if constexpr (GTYPE == kTypeQ6_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
                const int n = b >> 2;
                const int qid = b & 3;
                const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int l0 = half16 * 16;
                    const int sub = 2 * b + half16;
                    const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;
                    const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t src0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t src1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + (tg * 8 + b) * 32 + l0 + tig * 4);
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
            } else if constexpr (GTYPE == kTypeIQ4_XS) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
                const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
                const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
                const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;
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
            } else if constexpr (GTYPE == kTypeIQ4_NL) {
                const uint8_t* p0 = blk0 + b * 18;
                const uint8_t* p1 = blk1 + b * 18;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t raw0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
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
            } else if constexpr (GTYPE == kTypeQ2_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
                const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t sc0 = v0 ? blk0[2 * b + h] : 0u;
                    const uint8_t sc1 = v1 ? blk1[2 * b + h] : 0u;
                    const float ds0 = d0_all * (float) (sc0 & 0x0Fu), ms0 = m0_all * (float) (sc0 >> 4);
                    const float ds1 = d1_all * (float) (sc1 & 0x0Fu), ms1 = m1_all * (float) (sc1 >> 4);
                    const uint32_t q0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t q1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t a0 = (q0 >> shift) & 0x03030303u;
                    const uint32_t a1 = (q1 >> shift) & 0x03030303u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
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
            } else if constexpr (GTYPE == kTypeQ3_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 108) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 108) : 0.0f;
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dw0 = v0 ? (d0_all * (float) decode_q3k_scale(blk0 + 96, 2 * b + h)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) decode_q3k_scale(blk1 + 96, 2 * b + h)) : 0.0f;
                    const uint32_t ql0 = v0 ? ((smem_ld32_b2(blk0 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t ql1 = v1 ? ((smem_ld32_b2(blk1 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t mh0 = v0 ? (((smem_ld32_b2(blk0 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t mh1 = v1 ? (((smem_ld32_b2(blk1 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t a0 = v0 ? (uint32_t) __vsub4((int) (ql0 | mh0), 0x04040404) : 0u;
                    const uint32_t a1 = v1 ? (uint32_t) __vsub4((int) (ql1 | mh1), 0x04040404) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + h * 16 + tig * 4);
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
            } else if constexpr (GTYPE == kTypeIQ3_XXS) {
                const float d0_all = v0 ? (smem_ld_fp16_b2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_ld_fp16_b2(blk1) * 0.25f) : 0.0f;
                const uint32_t aux0 = v0 ? smem_ld32_b2(blk0 + 66 + 4 * b) : 0u;
                const uint32_t aux1 = v1 ? smem_ld32_b2(blk1 + 66 + 4 * b) : 0u;
                const float dw0 = v0 ? (d0_all * (float) (2u * (aux0 >> 28) + 1u)) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) (2u * (aux1 >> 28) + 1u)) : 0.0f;
                const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
                const uint32_t a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                                         ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                                         ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                                         ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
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
            } else if constexpr (GTYPE == kTypeIQ3_S) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const float dw0 = d0_all * (float) ls0;
                const float dw1 = d1_all * (float) ls1;
                const uint32_t qh0 = v0 ? (uint32_t) blk0[66 + b] : 0u;
                const uint32_t qh1 = v1 ? (uint32_t) blk1[66 + b] : 0u;
                const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
                const uint32_t a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                                         blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                                         blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                                         blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                                         blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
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
        __syncthreads();
    }

    // Reduce the 8 warps' partial sums using s_w as scratch (8 * MAX_T * 16 floats <= 8 * 16 * 16 * 4 = 8 KB;
    // use a dedicated small 4 KB / 8 KB smem buffer).
    __shared__ float s_red[8][MAX_T][16];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        s_red[warp][t0][g] = acc[nt][0];
        s_red[warp][t1][g] = acc[nt][1];
        s_red[warp][t0][8 + g] = acc[nt][2];
        s_red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = r_base + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][tk][lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Decode / Verify Kernel (legacy multi-warp, unused when ksplit runs) ----
template <int GTYPE, int NTILES, int WARPS = 2>
__global__ void __launch_bounds__(WARPS * 32) dense_i8_tc_decode_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int MAX_T = NTILES * 8;
    constexpr int NTHREADS = WARPS * 32;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int r_base = (int) blockIdx.x * (WARPS * 16) + warp * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = row_bytes_of(GTYPE, n_in);

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xs[MAX_T * 8];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][chunk_u32_of<GTYPE>()];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < MAX_T * 8; idx += NTHREADS) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = __dp4a(0x01010101, (int) x0, 0);
                    qsum = __dp4a(0x01010101, (int) x1, qsum);
                    qsum = __dp4a(0x01010101, (int) x2, qsum);
                    qsum = __dp4a(0x01010101, (int) x3, qsum);
                    qsum = __dp4a(0x01010101, (int) x4, qsum);
                    qsum = __dp4a(0x01010101, (int) x5, qsum);
                    qsum = __dp4a(0x01010101, (int) x6, qsum);
                    qsum = __dp4a(0x01010101, (int) x7, qsum);
                    s_xs[idx] = dx * (float) qsum;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) s_xs[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        stage_dense_rows16<GTYPE>(weights, r_base, n_out, rbytes, k_blk0, nb_here, lane, s_w[warp]);
        __syncthreads();

        if (r_base < n_out) {
            eval_kchunk_tc_smem<GTYPE, NTILES>(s_w[warp], v0, v1, nb_here, s_xq, s_dx, s_xs, g, tig, acc);
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) y[(size_t) t0 * n_out + r0] = acc[nt][0];
            if (t1 < T) y[(size_t) t1 * n_out + r0] = acc[nt][1];
        }
    }
    if (v1) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) y[(size_t) t0 * n_out + r1] = acc[nt][2];
            if (t1 < T) y[(size_t) t1 * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Wide Decode Kernel (T = 9..32): BM = 32 (2 warps) or BM = 64 (4 warps), BN = NTILES*8 ----
// Reuses eval_kchunk_tc directly: 2x-4x less s_xq smem churn than ksplit (BM=16), ZERO k-split epilogue sync!
template <int GTYPE, int BM, int NTILES>
__global__ void __launch_bounds__((BM / 16) * 32) dense_i8_tc_decode_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    constexpr int WARPS = BM / 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int BN = NTILES * 8;
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = (int) blockIdx.x * BM;
    const int r0 = m0 + warp * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int t_off = (int) blockIdx.y * BN;
    if (t_off >= T) return;
    xq += (size_t) t_off * (size_t) nb32;
    y += (size_t) t_off * (size_t) n_out;
    T = min(BN, T - t_off);
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    const uint8_t* w0 = weights + (size_t) (v0 ? r0 : 0) * rbytes;
    const uint8_t* w1 = weights + (size_t) (v1 ? r1 : 0) * rbytes;

    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[kNeedXs ? (BN * 8 * kXsMul) : 1];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, THREADS);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < BN * 8; idx += THREADS) {
            const int t_loc = idx >> 3;
            const int b = idx & 7;
            if (t_loc < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t_loc * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[idx * 2 + 0] = dx * (float) qsum0;
                        s_xs[idx * 2 + 1] = dx * (float) qsum1;
                    } else {
                        s_xs[idx] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    s_xs[idx * 2 + 0] = 0.0f;
                    s_xs[idx * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[idx] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (m0 + warp * 16 < n_out) {
            eval_kchunk_tc<GTYPE, NTILES>(w0, w1, v0, v1, nb_here, k_blk0, s_xq, s_dx, s_xs, g, tig, acc, s_grid);
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[nt][0];
            if (t0 + 1 < T) y[(size_t) (t0 + 1) * (size_t) n_out + (size_t) r0] = acc[nt][1];
        }
    }
    if (v1) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[nt][2];
            if (t0 + 1 < T) y[(size_t) (t0 + 1) * (size_t) n_out + (size_t) r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Coalesced uint4 SMEM-staged Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256 = 8 Q8_0 blocks = 272 B/row) ----
// Fixes the 75-87.5% GDDR6X cache-line waste of strided ld32_b2 reads on Q8_0: all 256 threads cooperatively load
// 16 rows x 272 bytes via 100%-coalesced 128-bit uint4 transactions (16 threads/row, zero integer division) into
// 4.35 KB of shared memory, then KW*TW=8 warps execute mma.m16n8k32 over all T <= 64 tokens in ONE weight pass!

template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_smem_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;   // 0..15
    const int w_vec = tid & 15;   // 0..15
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // All threads synchronized after final K chunk -> safe to reuse union u for KW reduction!
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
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


// ---- BM=32 Coalesced uint4 SMEM-staged Q8_0 INT8 TC Kernel for n_out >= 4096, T = 33..64 ----
// Halves X (s_xq) traffic & CTAs vs BM=16: 8 warps = 2 row-halves (RM=2) x 2 token-halves (TW=2) x 2 K-slices (KW=2).
__global__ void __launch_bounds__(256) dense_i8_tc_q8_smem_bm32_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int BN_W = 32;
    constexpr int BN = 64;
    constexpr int NTILES = 4;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 2;         // 0..1 (row half: +0 or +16)
    const int kw = (warp >> 1) & 1;   // 0..1 (K half: blocks 0..3 or 4..7)
    const int tw = warp & 1;          // 0..1 (token half: 0..31 or 32..63)

    const int m0 = (int) blockIdx.x * 32;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[2 * BN * 32];  // 2 * 64 * 32 * 4 = 16,384 B (fits inside x!)
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * 4;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row0 = tid >> 4;   // 0..15
    const int w_vec = tid & 15;    // 0..15

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        // Load 32 rows x 17 uint4 (two batches of 16 rows + 32 threads for vec 16!)
        if (m0 + w_row0 < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + w_row0) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row0 * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (m0 + 16 + w_row0 < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + 16 + w_row0) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + (16 + w_row0) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (tid < 32 && m0 + tid < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
            const int sr0 = rm * 16 + g;
            const int sr1 = sr0 + 8;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + sr0 * 272 + b * 34;
                const uint8_t* blk1 = s_w + sr1 * 272 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int lr0 = rm * 16 + g;
        u.red[(kw * BN + t0) * 32 + lr0] = acc[nt][0];
        u.red[(kw * BN + t1) * 32 + lr0] = acc[nt][1];
        u.red[(kw * BN + t0) * 32 + lr0 + 8] = acc[nt][2];
        u.red[(kw * BN + t1) * 32 + lr0 + 8] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        if (row < n_out) {
            y[(size_t) tk * n_out + row] = u.red[tk * 32 + lr] + u.red[(BN + tk) * 32 + lr];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

#include "dense_q6k_cpasync.cuh"

// ---- Double-Buffered cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256, T=1..64) ----
// Double-buffers Q8_0 weights and Q8_1 activations via L2-coherent cp.async.cg (LDGSTS.E.BYPASS.128, zero L1 stale
// hazard) pipelined across INT8 mma.m16n8k32 tiles.  Reuses sx/red in a union so T<=8 fits in 13.0 KiB (<= 16 KiB
// sm_120 SMEM carveout).  0-ULP bitwise identical to dense_i8_tc_q8_smem_kernel (T<=32 and T>32 n_out<4096) and to
// dense_i8_tc_q8_smem_bm32_kernel (T>32 n_out>=4096 via KW=2, TW=4, NTILES=2).
template <int KW, int TW, int NTILES, bool UsePdl>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* xq_, float* y_,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XSEG = 18;   // 288 / 16 = 18 uint4 segments per 8-block Q8_1 activation row

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;   // n_in / 256 >= 1
    const size_t rbytes = (size_t) chunks * 272u;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        alignas(16) uint8_t sx[2][BN][288];
        float red[KW * BN * 16];
    } u;

    const int w_row = tid >> 4;   // 0..15
    const int w_seg = tid & 15;   // 0..15
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);
    const uint8_t* const w_base0 = weights + (size_t) (w_ok ? (m0 + w_row) : 0) * rbytes + (size_t) w_seg * 16u;
    const uint8_t* const w_base1 = weights + (size_t) (w16_ok ? (m0 + tid) : 0) * rbytes + 256u;
    const int w_z0 = w_ok ? 16 : 0;
    const int w_z1 = w16_ok ? 16 : 0;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        const unsigned smem0 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem0), "l"(w_base0 + coff), "r"(w_z0) : "memory");
        if (tid < 16) {
            const unsigned smem1 = (unsigned) __cvta_generic_to_shared(&sw[slot][tid][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem1), "l"(w_base1 + coff), "r"(w_z1) : "memory");
        }
    };

    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);
    const size_t x_rbytes = (size_t) chunks * 288u;
    auto stage_x = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 288u;
        const int x_end = T * XSEG;
        for (int i = tid; i < x_end; i += 256) {
            const int tk = i / XSEG;
            const int seg = i - tk * XSEG;
            const uint8_t* src = x_bytes + (size_t) tk * x_rbytes + coff + (size_t) seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][seg * 16]);
            // Use L2-coherent cp.async.cg (LDGSTS.E.BYPASS.128) so xq_ is never served from stale SM L1.
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(src) : "memory");
        }
    };

    if constexpr (UsePdl) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        stage_w(0, 0);
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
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

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = sw[cur][g] + b * 34;
                const uint8_t* blk1 = sw[cur][g + 8] + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][tg] + b * 36 + 4 + tig * 4) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][tg] + b * 36 + 20 + tig * 4) : 0u;
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    if (t0 < T) {
                        const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                        acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                        acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    }
                    if (t1 < T) {
                        const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                        acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                        acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Trigger dependent launch AFTER the main K-loop finishes so a consumer on this stream
    // (e.g. gdn_conv) does not wake early and contend with concurrent side-stream projections (attn_gate).
    if constexpr (UsePdl) pdl_trigger();

    // All cp.async groups drained (wait_group 0 on final chunk) -> safe to reuse union u for KW reduction.
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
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
    (void) weights; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Swizzled cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16/32/64, T=17..64, single or 2/3-output) ----
// Replaces the 45.5 KiB SMEM / integer-division staging of <2,4,2>/<8,1,3>/<8,1,4> with:
//   - 0-bank-conflict XOR-swizzled s_xq4[BN*16] + transposed half2 broadcast s_dx[8][BN] (zero /18 div!)
//   - L2-streaming cp.async.cg weights (double-buffered for BM=16/32 single-out) + L1-cached X loads after pdl_wait()
//   - Exact 0-ULP bitwise identity to dense_i8_tc_q8_smem_bm32_kernel (KW=2) & dense_i8_tc_q8_smem_kernel (KW=8)
//   - Scalar-argument multi-output selection (STACK:0, LOCAL:0 on sm_86 and sm_120!)
template <int RM, int KW, int TW, int NTILES, int WBUFS, int MIN_CTA, bool UsePdl, bool MultiOut>
__global__ void __launch_bounds__(256, MIN_CTA) dense_i8_tc_q8_swiz_cpasync_kernel(
    const uint8_t* __restrict__ w0, float* y0_, int n0, int be0,
    const uint8_t* __restrict__ w1, float* y1_, int n1, int be1,
    const uint8_t* __restrict__ w2, float* y2_, int n2,
    const Q81Block* xq_, int n_in, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(RM * KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int BM = RM * 16;
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    const uint8_t* weights = w0;
    float* STRATA_PDL_RESTRICT y = y0_;
    int n_out = n0;
    int bx = (int) blockIdx.x;
    if constexpr (MultiOut) {
        if (bx < be0) {
            weights = w0; y = y0_; n_out = n0;
        } else if (bx < be1) {
            weights = w1; y = y1_; n_out = n1; bx -= be0;
        } else {
            weights = w2; y = y2_; n_out = n2; bx -= be1;
        }
    } else {
        (void) be0; (void) w1; (void) y1_; (void) n1; (void) be1; (void) w2; (void) y2_; (void) n2;
    }

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int rm = warp / (KW * TW);
    const int rem = warp - rm * (KW * TW);
    const int kw = rem / TW;
    const int tw = rem - kw * TW;

    const int m0 = bx * BM;
    const int lr0 = rm * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 272u;

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[WBUFS][BM][272];
            alignas(16) uint4 xq4[BN * 16];
            alignas(16) __half dx[8][BN];
        } k;
        float red[KW * BN * BM];
    } u;

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..15
    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
#pragma unroll
        for (int p = 0; p < RM; ++p) {
            const int lr = p * 16 + w_row0;
            const bool ok = (m0 + lr) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + lr) : 0) * rbytes + coff + (size_t) w_seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][lr][w_seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        if (tid < BM) {
            const bool ok = (m0 + tid) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + tid) : 0) * rbytes + coff + 256u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][tid][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
    };

    if constexpr (UsePdl) {
        // Prefetch constant chunk-0 weights before waiting on predecessor kernel writes (REVIEW-NV S4: wait before trigger).
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        pdl_trigger();
    } else if constexpr (WBUFS == 2) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = (WBUFS == 2) ? (chunk & 1) : 0;
        if constexpr (WBUFS == 1) {
            if (!(UsePdl && chunk == 0)) {
                stage_w(chunk, 0);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        const int kb0 = chunk << 3;
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            const int bs = b ^ (tk & 7);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * (size_t) nb32 + (size_t) (kb0 + b)];
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                u.k.dx[b][tk] = __low2half(blk.ds);
                u.k.xq4[tk * 16 + bs] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                u.k.xq4[tk * 16 + 8 + bs] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.k.dx[b][tk] = __ushort_as_half(0u);
                u.k.xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                u.k.xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if constexpr (WBUFS == 2) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = u.k.sw[cur][lr0] + b * 34;
                const uint8_t* blk1 = u.k.sw[cur][lr1] + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk0 + 2 + tig * 4) : smem_ld32_b2(blk0 + 2 + tig * 4)) : 0u;
                const uint32_t a2 = v0 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk0 + 18 + tig * 4) : smem_ld32_b2(blk0 + 18 + tig * 4)) : 0u;
                const uint32_t a1 = v1 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk1 + 2 + tig * 4) : smem_ld32_b2(blk1 + 2 + tig * 4)) : 0u;
                const uint32_t a3 = v1 ? ((b & 1) ? *reinterpret_cast<const uint32_t*>(blk1 + 18 + tig * 4) : smem_ld32_b2(blk1 + 18 + tig * 4)) : 0u;
                const int bs = b ^ g;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[b][t0]));
                    acc[nt][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * BM + lr0] = acc[nt][0];
        u.red[(kw * BN + t1) * BM + lr0] = acc[nt][1];
        u.red[(kw * BN + t0) * BM + lr1] = acc[nt][2];
        u.red[(kw * BN + t1) * BM + lr1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * BM; idx += 256) {
        const int tk = idx / BM;
        const int lr = idx - tk * BM;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * BM + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) w0; (void) y0_; (void) n0; (void) be0; (void) w1; (void) y1_; (void) n1; (void) be1;
    (void) w2; (void) y2_; (void) n2; (void) xq_; (void) n_in; (void) T;
#endif
}

