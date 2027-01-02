// iq: moe_tc_kq_w64_kernel_td.cuh - the W64 TC kernel (template TD)

#pragma once

template <int TD>
__global__ void __launch_bounds__(128, (TD == kW64TcQ6K) ? 3 : 4) moe_tc_kq_down_exact_kernel(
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
    constexpr bool kGroupB = (TD == kW64TcQ4K || TD == kW64TcQ5K);

    __shared__ union {
        alignas(16) uint8_t sw[2][64 * SB_S];
        alignas(16) float sout[kW64TcExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[2][8][2][kW64TcExactBN];
    __shared__ alignas(16) __half s_dx[2][8][kW64TcExactBN];
    __shared__ alignas(16) int16_t s_xsum8[kGroupB ? (2 * 8 * 4 * kW64TcExactBN) : 1];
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
        w64_tc_cpasync_w64<TD, false>(u.sw[1], w_down, nullptr, row_bytes, 1, tid, blob_lo, blob_hi);
        asm volatile("cp.async.commit_group;" ::: "memory");

        // 8 tokens x 2 sb x 8 b = 128 blocks -> 1 block per thread!
        {
            const int tk = tid >> 4;
            const int kb = (tid >> 3) & 1;
            const int b = tid & 7;
            if (tk < r_cnt) {
                const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b;
                s_dx[kb][b][tk] = __low2half(hb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                s_xq4[kb][b][0][tk] = make_uint4(w0, w1, w2, w3);
                s_xq4[kb][b][1][tk] = make_uint4(w4, w5, w6, w7);
                if constexpr (kGroupB) {
                    s_xsum8[((kb * 8 + b) * 4 + 0) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w4, __dp4a(0x01010101, (int) w0, 0));
                    s_xsum8[((kb * 8 + b) * 4 + 1) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w5, __dp4a(0x01010101, (int) w1, 0));
                    s_xsum8[((kb * 8 + b) * 4 + 2) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w6, __dp4a(0x01010101, (int) w2, 0));
                    s_xsum8[((kb * 8 + b) * 4 + 3) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w7, __dp4a(0x01010101, (int) w3, 0));
                }
            } else {
                s_dx[kb][b][tk] = __ushort_as_half(0u);
                s_xq4[kb][b][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[kb][b][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (kGroupB) {
                    s_xsum8[((kb * 8 + b) * 4 + 0) * kW64TcExactBN + tk] = 0;
                    s_xsum8[((kb * 8 + b) * 4 + 1) * kW64TcExactBN + tk] = 0;
                    s_xsum8[((kb * 8 + b) * 4 + 2) * kW64TcExactBN + tk] = 0;
                    s_xsum8[((kb * 8 + b) * 4 + 3) * kW64TcExactBN + tk] = 0;
                }
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if constexpr (kUnaligned) {
            if (__builtin_expect(tile_has_edge, 0)) {
                w64_tc_edge_fixup<TD, false>(u.sw[0], w_down, nullptr, row_bytes, 0, tid, blob_lo, blob_hi);
                w64_tc_edge_fixup<TD, false>(u.sw[1], w_down, nullptr, row_bytes, 1, tid, blob_lo, blob_hi);
            }
        }
        __syncthreads();

        const int o0_0 = kUnaligned ? (off0_base & 15) : 0;
        const int o1_0 = kUnaligned ? (off1_base & 15) : 0;
        const int o0_1 = kUnaligned ? ((off0_base + (SB_B & 15)) & 15) : 0;
        const int o1_1 = kUnaligned ? ((off1_base + (SB_B & 15)) & 15) : 0;
        const uint8_t* p0_0 = u.sw[0] + (size_t) wr0 * SB_S + o0_0;
        const uint8_t* p1_0 = u.sw[0] + (size_t) wr1 * SB_S + o1_0;
        const uint8_t* p0_1 = u.sw[1] + (size_t) wr0 * SB_S + o0_1;
        const uint8_t* p1_1 = u.sw[1] + (size_t) wr1 * SB_S + o1_1;

        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        if constexpr (kGroupB) {
            constexpr int kTree4[4] = {0, 2, 1, 3};
            float q_tmp[4], q_p0[4];
#pragma unroll 1
            for (int qi = 0; qi < 4; ++qi) {
                const int q4 = kTree4[qi];
                float j_tmp[4], j_p0[4], wq[4];
#pragma unroll 1
                for (int ji = 0; ji < 4; ++ji) {
                    const int j = kTree4[ji];
                    const int b0 = 2 * j, b1 = 2 * j + 1;
                    float t0[4] = {0.f, 0.f, 0.f, 0.f};
                    float t1[4] = {0.f, 0.f, 0.f, 0.f};
                    w64_tc_exact_q45k_accum<TD>(
                        p0_0, p1_0, j, q4,
                        reinterpret_cast<const uint32_t*>(s_xq4[0][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b0][1]),
                        reinterpret_cast<const uint32_t*>(s_xq4[0][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b1][1]),
                        s_dx[0][b0], s_dx[0][b1],
                        &s_xsum8[((0 * 8 + b0) * 4 + q4) * kW64TcExactBN], &s_xsum8[((0 * 8 + b1) * 4 + q4) * kW64TcExactBN],
                        g, tig, t0);
                    w64_tc_exact_q45k_accum<TD>(
                        p0_1, p1_1, j, q4,
                        reinterpret_cast<const uint32_t*>(s_xq4[1][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b0][1]),
                        reinterpret_cast<const uint32_t*>(s_xq4[1][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b1][1]),
                        s_dx[1][b0], s_dx[1][b1],
                        &s_xsum8[((1 * 8 + b0) * 4 + q4) * kW64TcExactBN], &s_xsum8[((1 * 8 + b1) * 4 + q4) * kW64TcExactBN],
                        g, tig, t1);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float vj = __fadd_rn(t0[k], t1[k]);
                        if (ji == 0 || ji == 2) j_tmp[k] = vj;
                        else if (ji == 1) j_p0[k] = __fadd_rn(j_tmp[k], vj);
                        else wq[k] = __fadd_rn(j_p0[k], __fadd_rn(j_tmp[k], vj));
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (qi == 0 || qi == 2) q_tmp[k] = wq[k];
                    else if (qi == 1) q_p0[k] = __fadd_rn(q_tmp[k], wq[k]);
                    else acc[k] = __fadd_rn(q_p0[k], __fadd_rn(q_tmp[k], wq[k]));
                }
            }
        } else {
            float st[5][4];
#pragma unroll 1
            for (int step = 0; step < 32; ++step) {
                const int iqs = (int) (__brev((unsigned) step) >> 27);
                const int n = iqs >> 4;
                const int qhalf = (iqs & 15) >> 3;
                const int b0 = 4 * n + qhalf;
                const int b1 = b0 + 2;
                float v[4] = {0.f, 0.f, 0.f, 0.f};
                w64_tc_exact_q6k_accum(p0_0, p1_0, iqs,
                                       reinterpret_cast<const uint32_t*>(s_xq4[0][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b0][1]),
                                       reinterpret_cast<const uint32_t*>(s_xq4[0][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b1][1]),
                                       s_dx[0][b0], s_dx[0][b1], g, tig, v);
                w64_tc_exact_q6k_accum(p0_1, p1_1, iqs,
                                       reinterpret_cast<const uint32_t*>(s_xq4[1][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b0][1]),
                                       reinterpret_cast<const uint32_t*>(s_xq4[1][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b1][1]),
                                       s_dx[1][b0], s_dx[1][b1], g, tig, v);
                int lvl = 0;
                int m = step;
                while (m & 1) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] = __fadd_rn(st[lvl][k], v[k]);
                    ++lvl;
                    m >>= 1;
                }
                if (lvl < 5) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) st[lvl][k] = v[k];
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[k] = v[k];
                }
            }
        }
        __syncthreads();

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0]; u.sout[t0][wr1] = acc[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[1]; u.sout[t1][wr1] = acc[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        if (tid < total_f4) {
            const int r = tid >> 4;
            const int c = (tid & 15) << 2;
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

static bool moe_w64_tc_type_ok(int t, bool kqp_ext = false) noexcept {
    if (t == kW64TcQ4K || t == kW64TcQ5K
#ifdef STRATA_Q6K_EXPERTS
        || t == kW64TcQ6K
#endif
    ) return true;
    if (kqp_ext && (t == kW64TcQ2K || t == kW64TcQ3K || t == kW64TcIQ4XS || t == kW64TcQ2_0)) return true;
    return false;
}

static int moe_w64_tc_mode(int& sm_cnt_out, bool exp_mode_default_ok) {
    const char* e = std::getenv("STRATA_MOE_W64_TC");
    int want = -1;
    if (e != nullptr && e[0] != 0) {
        want = std::atoi(e);
        if (want <= 0) return 0;
    } else if (strata::core::kqp_parallel_moe_mode() > 0 && exp_mode_default_ok) {
        // STRATA_KQP_PARALLEL=1 opt-in:
        //   EXACT mode (default): mode 10 = 0-ULP exact multiplicity-bucketed (tc_min=4 default), mode 11 = 0-ULP all-TC.
        //   FAST mode:            mode 8  = fast multiplicity-bucketed, mode 9 = fast all-TC.
        if (strata::core::kqp_parallel_fast()) {
            want = (strata::core::kqp_parallel_moe_mode() == 2) ? 9 : 8;
        } else {
            want = (strata::core::kqp_parallel_moe_mode() == 2) ? 11 : 10;
        }
    } else if (!exp_mode_default_ok) {
        return 0;   // Non-default explicit STRATA_EXP_MODE (!= 8) disables auto-dispatch
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> cap[64];   // 0=unknown, -1=unsupported, 1=sm80+ opt-in, 2=desktop sm_120 default ON
    static std::atomic<int> sm_cache[64];
    int c = cap[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int maj = 0, mnr = 0, sms = 0;
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok_bin = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                            strata::cc_major_of(maj) >= 8 && sms > 0 &&
                            cudaFuncGetAttributes(&fa0, moe_tc_kq_gu_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                            cudaFuncGetAttributes(&fa1, moe_tc_kq_down_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok_bin) {
            (void) cudaGetLastError();
            c = -1;
        } else {
            sm_cache[dev].store(sms, std::memory_order_relaxed);
            c = (strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) ? 2 : 1;
        }
        cap[dev].store(c, std::memory_order_release);
    }
    if (c <= 0) return 0;
    sm_cnt_out = sm_cache[dev].load(std::memory_order_relaxed);
    if (sm_cnt_out <= 0) sm_cnt_out = 1;
    if (want > 0) return want;
    if (!strata::program::batch_window_planner::allow_tier2_w64_tc(
            want, strata::program::batch_window_planner::planner_mode())) return 0;
#ifdef STRATA_RTX30_CUDA
    // Default mode 10 on desktop sm_120 (#8211 opt-in) for Qwen4-35B-A3B (0-ULP exact multiplicity-bucketed
    // Swap-AB INT8 Tensor Core across all 7 GSQ-RCO/K-quant formats from T>=8 through T=64), falling back to
    // mode 1 on other shapes; sm_86 under STRATA_RTX30_Q4=1 fast mode keeps mode 1.
    if (c == 2) return 10;
    if (c == 1 && strata::core::rtx30_q4_fast(dev) &&
        strata::core::rtx30_q4_feature_fast("STRATA_RTX30_Q4_MOE_W64_TC", true)) {
        return 1;
    }
    return 0;
#else  // not STRATA_RTX30_CUDA: the base text
    // Default mode 10 on desktop sm_120 (#8211 opt-in): 0-ULP exact multiplicity-bucketed INT8 TC for T>=8..64.
    return c == 2 ? 10 : 0;
#endif  // STRATA_RTX30_CUDA
}

// Returns:
//   0 = skipped (caller runs standard mode-8 for all experts)
//   1 = ALL experts GU+Down complete in TC (caller returns immediately)
//   2 = ALL experts GU complete in TC, Down delegated to mode-8 (mode=3/4 Q6_K Down)
//   3 = HOT experts (cnt >= min_cnt) GU+Down complete in TC; caller runs compact cold-only (cnt < min_cnt) mode-8 GU+Down (mode=5/6/7/8/10)
//   4 = HOT experts (cnt >= min_cnt) GU complete in TC; caller runs compact cold-only mode-8 GU + full mode-8 Q6_K Down (mode=7 Q6_K)
