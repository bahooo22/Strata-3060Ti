// iq: moe_tc_kq_w64_kernel.cuh - the W64 TC kernel (template TG)

#pragma once

template <int TG>
__global__ void __launch_bounds__(128, (TG == kW64TcQ6K) ? 4 : 3) moe_tc_kq_gu_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TG>();
    constexpr int WBUFS = (TG == kW64TcQ6K) ? 1 : 2;
    constexpr bool kNeedXs = (TG == kW64TcQ4K || TG == kW64TcQ5K);
    constexpr bool kNeedHalfXs = (TG == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[WBUFS][64 * SB_S];
        struct {
            float gate[kW64TcBN][32];
            float up[kW64TcBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * kW64TcBN) : 1];
    __shared__ alignas(16) int32_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcBN) : 1];
    __shared__ int32_t s_tok[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);   // n_ff / 32
    const int n_sb = (int) (L.n_embd >> 8);    // n_embd / 256
    const int nb_x = (int) (L.n_embd >> 5);    // n_embd / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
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

        if constexpr (WBUFS == 2) {
            w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, 0, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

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

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            const int cur = (WBUFS == 2) ? (kb & 1) : 0;
            if constexpr (WBUFS == 1) {
                w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            // Load <=16 tokens x 8 Q8_1 blocks into XOR-swizzled s_xq4 + half2 s_dx + s_xs / s_xhalf (1 thread = 1 Q8_1 block!)
            const int tk = tid >> 3;    // 0..15
            const int b8 = tid & 7;     // 0..7
            const int bs = b8 ^ (tk & 7);
            const int tok = s_tok[tk];
            if (tok >= 0) {
                const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                const __half dh = __low2half(xb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(xb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                } else if constexpr (kNeedHalfXs) {
                    int u0 = __dp4a(0x01010101, (int) w0, 0);
                    u0 = __dp4a(0x01010101, (int) w1, u0);
                    u0 = __dp4a(0x01010101, (int) w2, u0);
                    u0 = __dp4a(0x01010101, (int) w3, u0);
                    int u1 = __dp4a(0x01010101, (int) w4, 0);
                    u1 = __dp4a(0x01010101, (int) w5, u1);
                    u1 = __dp4a(0x01010101, (int) w6, u1);
                    u1 = __dp4a(0x01010101, (int) w7, u1);
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = u0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = u1;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs) s_xs[b8 * kW64TcBN + tk] = 0.0f;
                if constexpr (kNeedHalfXs) {
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = 0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = 0;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup<TG, true>(u.sw[cur], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if constexpr (WBUFS == 2) {
                if (kb + 1 < n_sb) {
                    w64_tc_cpasync_w64<TG, true>(u.sw[cur ^ 1], w_gate, w_up, row_bytes, kb + 1, tid, blob_lo, blob_hi);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            w64_tc_mma_sb<TG>(u.sw[cur] + (size_t) wr0 * SB_S + o0, u.sw[cur] + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, s_xhalf, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Write 32 gate + 32 up rows into union-shared u.epi (u.sw is dead after K loop)
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0][0]; dst_mat[t0][lr1] = acc[0][2]; }
        if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[0][1]; dst_mat[t1][lr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { dst_mat[8 + t0][lr0] = acc[1][0]; dst_mat[8 + t0][lr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { dst_mat[8 + t1][lr0] = acc[1][1]; dst_mat[8 + t1][lr1] = acc[1][3]; }
        }
        __syncthreads();

        // Fused SwiGLU + Q8_1 quantization via shared q8_1_store (#606 finite guard, exact ds.y = sum(hv)):
        // 1 warp = 32 lanes = 1 exact block_q8_1!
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

// Stage 2: Lock-free Swap-AB INT8 TC Down projection (64 output rows x <=16 tokens per tile, 128 threads/CTA).
template <int TD>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_down_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_dst_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* STRATA_PDL_RESTRICT out = out_;

    constexpr int SB_B = w64_tc_sb_bytes<TD>();
    constexpr int SB_S = w64_tc_sb_stride<TD>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TD>();
    constexpr bool kNeedXs = (TD == kW64TcQ4K || TD == kW64TcQ5K);
    constexpr bool kNeedHalfXs = (TD == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[64 * SB_S];
        alignas(16) float sout[kW64TcBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * kW64TcBN) : 1];
    __shared__ alignas(16) int32_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcBN) : 1];
    __shared__ int32_t s_dst[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int n_sb = (int) (L.n_ff >> 8);        // n_ff / 256
    const int nb_h = (int) (L.n_ff >> 5);        // n_ff / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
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

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            w64_tc_cpasync_w64<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");

            const int tk = tid >> 3;
            const int b8 = tid & 7;
            const int bs = b8 ^ (tk & 7);
            if (tk < r_cnt) {
                const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                const __half dh = __low2half(hb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                } else if constexpr (kNeedHalfXs) {
                    int u0 = __dp4a(0x01010101, (int) w0, 0);
                    u0 = __dp4a(0x01010101, (int) w1, u0);
                    u0 = __dp4a(0x01010101, (int) w2, u0);
                    u0 = __dp4a(0x01010101, (int) w3, u0);
                    int u1 = __dp4a(0x01010101, (int) w4, 0);
                    u1 = __dp4a(0x01010101, (int) w5, u1);
                    u1 = __dp4a(0x01010101, (int) w6, u1);
                    u1 = __dp4a(0x01010101, (int) w7, u1);
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = u0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = u1;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs) s_xs[b8 * kW64TcBN + tk] = 0.0f;
                if constexpr (kNeedHalfXs) {
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = 0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = 0;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            w64_tc_mma_sb<TD>(u.sw + (size_t) wr0 * SB_S + o0, u.sw + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, s_xhalf, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Union-shared coalesced float4 epilogue (lock-free, 0 atomicAdd)
        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0][0]; u.sout[t0][wr1] = acc[0][2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[0][1]; u.sout[t1][wr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { u.sout[8 + t0][wr0] = acc[1][0]; u.sout[8 + t0][wr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { u.sout[8 + t1][wr0] = acc[1][1]; u.sout[8 + t1][wr1] = acc[1][3]; }
        }
        __syncthreads();

        // 16 float4s per row (64 floats), 128 threads write 8 rows per pass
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

// ============================================================================
// EXACT 0.000000-ULP INT8 Tensor Core Grouped MoE (STRATA_KQP_PARALLEL=1 / _EXACT=1)
//
// Computes exact int32 subblock dots via mma.sync.aligned.m16n8k32 / m16n8k16,
// applies the exact Split<TY> / S27<TY> per-item float formula, and reduces across
// K in the exact warp_sum / subwarp_sum binary-tree lane order of native_gu_fused_kernel
// and native_down_lds_kernel -> max_ulp_diff == 0 (memcmp == 0) across all 7 formats
// (Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23, Q2_0=42).
// ============================================================================

__device__ __forceinline__ void w64_tc_decode_k4_sc_u8(const uint8_t* scales, int sb, uint8_t& sc, uint8_t& mn) {
    if (sb < 4) {
        sc = scales[sb] & 63u;
        mn = scales[sb + 4] & 63u;
    } else {
        sc = (uint8_t) ((scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4));
        mn = (uint8_t) ((scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4));
    }
}

template <int GTYPE>
__device__ __forceinline__ void w64_tc_cpasync_w16_8sb(
    uint8_t* s_w, const uint8_t* w_base, size_t row_bytes, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    constexpr bool kUnaligned = w64_tc_is_unaligned<GTYPE>();
    const int kb = tid >> 4;   // 0..7
    const int hl = tid & 15;   // 0..15
    if (hl < SEGS) {
        const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
#pragma unroll
        for (int sr = 0; sr < 16; ++sr) {
            const uintptr_t raw = reinterpret_cast<uintptr_t>(w_base) + (size_t) sr * row_bytes + (size_t) kb * (size_t) SB_B;
            uint8_t* dst_sb = s_w + (size_t) (sr * 8 + kb) * (size_t) SB_S + (size_t) hl * 16u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(dst_sb);
            if constexpr (kUnaligned) {
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) hl * 16u;
                const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            } else {
                const uintptr_t addr = raw + (size_t) hl * 16u;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
#else
    (void) s_w; (void) w_base; (void) row_bytes; (void) tid; (void) blob_lo; (void) blob_hi;
#endif
}

template <int GTYPE>
__device__ __forceinline__ void w64_tc_edge_fixup_w16_8sb(
    uint8_t* s_w, const uint8_t* w_base, size_t row_bytes, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    const int kb = tid >> 4;
    const int hl = tid & 15;
    if (hl < SEGS) {
#pragma unroll 1
        for (int sr = 0; sr < 16; ++sr) {
            const uintptr_t raw = reinterpret_cast<uintptr_t>(w_base) + (size_t) sr * row_bytes + (size_t) kb * (size_t) SB_B;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) hl * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + (size_t) SB_B) ? (addr + 16u) : (raw + (size_t) SB_B);
                uint8_t* dst = s_w + (size_t) (sr * 8 + kb) * (size_t) SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

// Group A (IQ4_XS=23, Q2_K=10, Q3_K=11, Q2_0=42): fast full-superblock 0-ULP exact INT8 TC evaluator for BN=8.
// Matches w64_tc_mma_sb's exact 1x header/decompression reuse and XOR-swizzled SMEM reads (zero redundant loads),
// outputting all 8 per-subblock partials into dst[0..7][0..3] in exact Split<GTYPE> arithmetic.
