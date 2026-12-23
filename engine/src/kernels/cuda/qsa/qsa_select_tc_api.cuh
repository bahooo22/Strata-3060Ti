// qsa: qsa_block_scores_tc - the tensor-core block-scores dispatch

#pragma once


bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
#if defined(__HIPCC__)
    // AMD: the gfx12 (RDNA4) WMMA scorer, opt-in (STRATA_SELECT_WMMA=1): it selects slightly differently from the warp
    // kernel (254/256 queries the same), so the default keeps the warp kernel; every other target keeps it too (false)
    static const bool wmma_env = [] {
        const char* v = std::getenv("STRATA_SELECT_WMMA");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    // STRATA_HALO_Q4 fast form + STRATA_HALO_Q4_SELECT_WMMA=1 (opt-in; STRATA_SELECT_WMMA unset): the same WMMA scorer on the
    // Strix Halo (not bitwise: a few cells flip at the cut-off).  Off by default: the Halo switch keeps the exact scorer.
    static const bool halo_wmma_sub = [] {
        const char* s = std::getenv("STRATA_HALO_Q4_SELECT_WMMA");
        return std::getenv("STRATA_SELECT_WMMA") == nullptr && s != nullptr && s[0] == '1';
    }();
    const int r9700_sel = (std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_SIMT") == nullptr && strata::core::r9700_pf_fast())
                              ? strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_SELECT", 2)
                              : ((std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_SIMT") == nullptr && strata::core::r9700_pf_exact())
                                 ? strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_SELECT", 0) : 0);
    const bool wmma_on = wmma_env || (halo_wmma_sub && qsa_halo_mode() == 2) || (r9700_sel == 2);
    // any HIP card: the FP32 tiled scorer, opt-in as on CUDA (STRATA_SELECT_SIMT=1; another summation order than the
    // warp kernel, so the default keeps the warp kernel).  RX 6900 XT, 256 queries at 128K: 2.71 -> 0.587 ms
    // STRATA_SELECT_SIMT=2 (#2071): block_scores_simt2_kernel, 32 x 128 tiles with the next K chunk in registers (the same
    // bits as =1), as on CUDA.  RX 6900 XT, 2x, 32K / 128K prompt: +1% over =1 (E457)
    // unset: -1.  The community switch (strata/core/amd_community.hpp, STRATA_AMD_COMMUNITY_TUNING, on by default) makes mode 2
    // the default on gfx103x only (RX 6000, where #3073's contributor measured it: 119K prompt -6.5%); any value of the variable wins.
    static const int simt_env = [] {
        const char* v = std::getenv("STRATA_SELECT_SIMT");
        return v == nullptr ? -1 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
    }();
    static const bool community_on = strata::amd_community::tuning_on();
    const int simt_v = simt_env >= 0 ? simt_env : (r9700_sel == 1 ? 2 : (community_on && sel_gfx103_device() ? 2 : 0));
    // STRATA_SELECT_ALT_MIN_TOKENS=N: the simt / WMMA scorer acts only for a read whose reach is at least N tokens (blocks of R = 4);
    // a shorter one keeps the warp kernel.  On the R9700 (p620) neither scorer gains below ~24K tokens and simt2's values move more
    // there, so the gfx12 default sets it (arch_defaults.cpp); the community simt2 default of gfx103x starts at 28,672 tokens, just under the
    // 31K its contributor measured.  Unset: no limit for a scorer the user asked for.
    static const int64_t alt_min_env = [] {
        const char* v = std::getenv("STRATA_SELECT_ALT_MIN_TOKENS");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    if (simt_v != 0 || wmma_on) {
        const int64_t reach_all = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t min_tok = alt_min_env >= 0 ? alt_min_env : (r9700_sel > 0 ? (int64_t) 16384 : (simt_env < 0 && simt_v == 2 ? (int64_t) 28672 : (int64_t) 0));
        if (reach_all * R < min_tok) return false;
    }
    if (simt_v != 0 && !(wmma_on && sel_gfx12_device())) {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const bool rdna2 = sel_gfx103_device();
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT=%d), tiles %s\n", simt_v,
                         simt_v == 2 ? "simt2 32x128 (#2071)" : rdna2 ? "32/128/16/8 (gfx103x)" : "32/64/32/4");
        if (simt_v == 2) {
            const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
            if (grid.y > 65535) return false;
            strata::dispatch::Stats::get().note("qsa_pf_simt2");
            block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                       max_blocks, reach, scores);
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                    scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt2): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
        strata::dispatch::Stats::get().note("qsa_pf_simt1");
        return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream, rdna2);
    }
    if (!wmma_on || !sel_gfx12_device()) return false;
    {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        strata::dispatch::Stats::get().note("qsa_pf_wmma");
        int dev = -1;
        const bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
        if (!dev_ok) (void) cudaGetLastError();
        const bool r97_on = dev_ok && strata::core::r9700_pf_active(dev);
        static const int sel_f16_env = [] {
            const char* e = std::getenv("STRATA_R9700_Q4_PF_SEL_F16");
            return (e != nullptr && e[0] != '\0') ? std::atoi(e) : -1;
        }();
        const int sel_f16 = r97_on ? (sel_f16_env >= 0 ? sel_f16_env : (strata::core::r9700_pf_fast(dev) ? 1 : 0)) : 0;
        if (sel_f16 == 1) {
            static strata::core::PerDeviceScratch<_Float16> s_pf16;
            const int64_t need = reach * IDX_DIM;
            const int64_t alloc_n = (max_blocks > reach ? max_blocks : reach) * IDX_DIM;
            const auto pf16_res = s_pf16.ensure(
                dev, need, alloc_n,
                [&] { (void) cudaStreamSynchronize((cudaStream_t) stream); },
                [](_Float16* p) { (void) cudaFree(p); },
                [](_Float16** p, int64_t elems) {
                    if (cudaMalloc((void**) p, (size_t) elems * sizeof(_Float16)) == cudaSuccess) return true;
                    (void) cudaGetLastError();
                    return false;
                });
            if (pf16_res.ptr != nullptr) {
                const int64_t nv8 = need / 8;
                pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(pooled, pf16_res.ptr, nv8);
                const int64_t per = (int64_t) 8 * WITER_R97 * 16;
                const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
                block_scores_wmma_f16_r9700_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(pf16_res.ptr, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                const int64_t per = (int64_t) 4 * WITER_R97 * 16;
                const dim3 grid((unsigned) ((nq + WQT - 1) / WQT), (unsigned) ((reach + per - 1) / per));
                block_scores_wmma_f16_2s_r9700_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
        } else if (sel_f16 == 2) {
            const int64_t per = (int64_t) 4 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT - 1) / WQT), (unsigned) ((reach + per - 1) / per));
            block_scores_wmma_f16_2s_r9700_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        } else {
            const int64_t per = (int64_t) 4 * WITER * 16;
            const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WQT - 1) / WQT));
            block_scores_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        }
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
#else
    int dev = 0;
    int dev_cc_val = 0;
    {   // sm_80 or newer (TF32 / FP16 MMA); an older card keeps the warp kernel
        static std::atomic<int> dev_cc[64];
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        dev_cc_val = dev_cc[dev].load(std::memory_order_acquire);
        if (dev_cc_val == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // STRATA_QSA_WARP=1|select (an A/B arm): the pre-sm_80 kernels on any card, as RTX 20 runs them
            const char* w = std::getenv("STRATA_QSA_WARP");
            dev_cc_val = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 75 : strata::cc_of(major, minor);
            dev_cc[dev].store(dev_cc_val, std::memory_order_release);
        }
        if (dev_cc_val < 80) {
            // no TF32 tensor cores: the FP32 tiled kernel, opt-in (STRATA_SELECT_SIMT=1): its sum order differs from the
            // warp kernel's, so the default stays the caller's warp kernel and the output bytes stay the same
            // STRATA_SELECT_SIMT=2: block_scores_simt2_kernel (the same bits as =1, larger tiles)
            static const int simt = [] {
                const char* v = std::getenv("STRATA_SELECT_SIMT");
                return v == nullptr ? 0 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
            }();
            if (!simt) return false;
            const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
            if (simt == 2) {
                // STRATA_SIMT2_TILE=2: 64 x 64 tiles (measured slower: 400K 3.00 vs 2.82 ms)
                static const int tile = [] { const char* v = std::getenv("STRATA_SIMT2_TILE"); return v ? std::atoi(v) : 1; }();
                if (tile != 2) {
                    const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
                    if (grid.y > 65535) return false;
                    strata::dispatch::Stats::get().note("qsa_pf_simt2");
                    block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                               max_blocks, reach, scores);
                } else {
                    const dim3 grid((unsigned) ((reach + 63) / 64), (unsigned) ((nq + 63) / 64));
                    if (grid.y > 65535) return false;
                    strata::dispatch::Stats::get().note("qsa_pf_simt2");
                    block_scores_simt2_kernel<64, 64><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                              max_blocks, reach, scores);
                }
                block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                        scores);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", cudaGetErrorString(e)); std::exit(1); }
                return true;
            }
            strata::dispatch::Stats::get().note("qsa_pf_simt1");
            return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream,
                                     false);
        }
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    // STRATA_SELECT_TC_V2 (#8211's scorer, claimed bitwise the TF32 kernel's): the user's 0 / 1 wins; unset, a card of the #8211 table
    // (strata/core/nv8211.hpp: STRATA_NV8211=0 or the architecture's STRATA_SM*_PERF=0 give the released block_scores_tc_kernel back)
    static const int tc_v2_env = [] {
        const char* v = std::getenv("STRATA_SELECT_TC_V2");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] != '0' ? 1 : 0);
    }();
    const bool tc_v2_on = tc_v2_env >= 0 ? (tc_v2_env != 0) : strata::nv8211_device(dev);
    static const int f16_env = [] {
        const char* v = std::getenv("STRATA_SELECT_F16");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] == '1' ? 1 : (v[0] == '2' ? 2 : (v[0] == '3' ? 3 : 0));
    }();
    // REVIEW-NV B2b: the Ozaki 3xFP16 scorer (=3) rounds differently from the TF32 scorers (and turns |q| or |k| >= 65520 into NaN in the
    // ordering), so it is opt-in on every card, as =1 / =2 are: STRATA_SELECT_F16=3.  Unset: 0.
#ifdef STRATA_RTX30_CUDA
    const int f16_sel = (f16_env >= 0) ? f16_env : (strata::prefill::rtx30_q4_pf_exp(dev) ? 1 : 0);
#else  // not STRATA_RTX30_CUDA: the base text
    const int f16_sel = (f16_env >= 0) ? f16_env : 0;
#endif  // STRATA_RTX30_CUDA
    const int adev = dev;
    static std::atomic<int> v2_bin_ok[64];
    int bok = v2_bin_ok[adev].load(std::memory_order_acquire);
    if (bok == 0) {
        cudaFuncAttributes fa{};
        const bool ok80 = cudaFuncGetAttributes(&fa, block_scores_tc_v2_kernel) == cudaSuccess && fa.binaryVersion >= 80;
        cudaGetLastError();
        bok = ok80 ? 1 : -1;
        v2_bin_ok[adev].store(bok, std::memory_order_release);
    }
    if (bok > 0 && f16_sel == 3) {
        const int64_t per_v2 = (int64_t) TC_NB * TC2_ITER;
        const int64_t btiles_v2 = (reach + per_v2 - 1) / per_v2;
        if (btiles_v2 <= 65535 && (nq + TC_QT - 1) / TC_QT <= 65535) {
            static std::atomic<bool> carve_fp16x3[64];
            if (!carve_fp16x3[adev].load(std::memory_order_acquire)) {
                cudaFuncSetAttribute(block_scores_tc_v2_fp16x3_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                carve_fp16x3[adev].store(true, std::memory_order_release);
            }
            const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT), (unsigned) btiles_v2);
            strata::dispatch::Stats::get().note("qsa_pf_f16x3");
            block_scores_tc_v2_fp16x3_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
                pooled, q_idx, steps, nq, max_blocks, reach, scores);
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(
                dead, q_idx, steps, max_blocks, scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (fp16x3): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
    if (bok > 0 && (f16_sel == 1 || f16_sel == 2)) {
        const int64_t per_f16 = (int64_t) TCF_NB * TCF_ITER;
        const int64_t btiles_f16 = (reach + per_f16 - 1) / per_f16;
        if (btiles_f16 <= 65535 && (nq + TCF_QT - 1) / TCF_QT <= 65535) {
            static std::atomic<bool> carve_f16[64];
            if (!carve_f16[adev].load(std::memory_order_acquire)) {
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                carve_f16[adev].store(true, std::memory_order_release);
            }
            const dim3 grid((unsigned) ((nq + TCF_QT - 1) / TCF_QT), (unsigned) btiles_f16);
            if (f16_sel == 2) {
                strata::dispatch::Stats::get().note("qsa_pf_bf16");
                block_scores_tc_v2_f16_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                strata::dispatch::Stats::get().note("qsa_pf_f16");
                block_scores_tc_v2_f16_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (f16): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
    const int64_t per_v2 = (int64_t) TC_NB * TC2_ITER;
    const int64_t btiles_v2 = (reach + per_v2 - 1) / per_v2;
#if !defined(STRATA_GPU_METAL)
    static const bool tilecert_qsa_on = [] {
        const char* v = std::getenv("STRATA_TILECERT_QSA");
        return v != nullptr && strata::kernels::tilecert_qsa::parse_mode(v) == 1;
    }();
    if (bok > 0 && tc_v2_on && tilecert_qsa_on && btiles_v2 <= 65535) {
        static std::atomic<bool> carve_v2_tc[64];
        if (!carve_v2_tc[adev].load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(block_scores_tc_v2_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            carve_v2_tc[adev].store(true, std::memory_order_release);
        }
        const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT), (unsigned) btiles_v2);
        strata::dispatch::Stats::get().note("tilecert_qsa_tc_v2");
        block_scores_tc_v2_tc_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (v2-tc): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
#endif
    if (bok > 0 && tc_v2_on && btiles_v2 <= 65535) {
        static std::atomic<bool> carve_v2[64];
        if (!carve_v2[adev].load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(block_scores_tc_v2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            carve_v2[adev].store(true, std::memory_order_release);
        }
        const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT), (unsigned) btiles_v2);
        strata::dispatch::Stats::get().note("qsa_pf_tc_v2");
        block_scores_tc_v2_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (v2): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    if (!attr[adev]) {
        if (cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[adev] = true;
    }
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    strata::dispatch::Stats::get().note("qsa_pf_tc_v1");
    block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}
