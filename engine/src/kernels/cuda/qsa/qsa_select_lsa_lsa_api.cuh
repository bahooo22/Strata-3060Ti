// qsa: qsa_select_lsa_lsa_api.cuh - qsa_block_select_lsa API

#pragma once

bool qsa_block_select_lsa(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids,
                          void* stream, int64_t active_blocks, void* scratch, uint64_t scratch_bytes,
                          int64_t pooled_prep_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
#if defined(__HIPCC__)
    // STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score WMMA + 4-CTA/CU FP16 top-k (halves 257 GB -> 128 GB at 128K!).
    // Reuses caller's sel_scores buffer as uint16_t[nq, max_blocks] (half its FP32 size -> 0 extra VRAM!).
    if (!qsa_lsa_exact_mode() && sel_gfx12_device() && strata::core::r9700_pf_fast() &&
#if defined(_WIN32)
        // Windows WDDM R9700: default to WMMA LSA path (0 faults across 64K/128K/256K); opt-in via STRATA_R9700_Q4_PF_SEL_H16=1.
        strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_SEL_H16", false) &&
#else
        strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_SEL_H16", true) &&
#endif
        scratch != nullptr && scratch_bytes >= (uint64_t) nq * (uint64_t) ((reach + 7) & ~7) * sizeof(uint16_t)) {
        const int64_t sc_ld = (reach + 7) & ~7;
        int h16_dev = -1;
        if (cudaGetDevice(&h16_dev) != cudaSuccess) { (void) cudaGetLastError(); h16_dev = -1; }
        static strata::core::PerDeviceScratch<_Float16> s_h16_pf;
        const int64_t conv_blocks = pooled_prep_blocks > reach ? pooled_prep_blocks : reach;
        const int64_t need_f16 = conv_blocks * IDX_DIM;
        const int64_t alloc_f16 = (max_blocks > conv_blocks ? max_blocks : conv_blocks) * IDX_DIM;
        cudaStream_t st = (cudaStream_t) stream;
        const auto h16_res = s_h16_pf.ensure(
            h16_dev, need_f16, alloc_f16,
            [&] { (void) cudaStreamSynchronize(st); },
            [](_Float16* p) { (void) cudaFree(p); },
            [](_Float16** p, int64_t elems) {
                if (cudaMalloc((void**) p, (size_t) elems * sizeof(_Float16)) == cudaSuccess) return true;
                (void) cudaGetLastError();
                return false;
            });
        if (h16_res.ptr != nullptr) {
            if (pooled_prep_blocks >= 0 || h16_res.allocated) {
                const int64_t nv8 = need_f16 / 8;
                pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, h16_res.ptr, nv8);
            }
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            uint16_t* h16_sc = reinterpret_cast<uint16_t*>(scratch);
            block_scores_wmma_h16_r9700_kernel<<<grid, 256, 0, st>>>(h16_res.ptr, q_idx, steps, nq, sc_ld, reach, h16_sc);
            block_topk_wide_h16_r9700_kernel<<<(unsigned) nq, 256, 0, st>>>(h16_sc, steps, sc_ld, cap, ids);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_select_h16_r9700: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }

#elif defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
    // K4 (CUDA sm_80+, STRATA_QSA_SELECT_H16=1): pooled_f16 (fixed tail of sel_scores) + TCF_QT=64 H16 scorer + 4-CTA/SM H16 topk.
    if (qsa_select_h16_cuda_enabled() && scratch != nullptr) {
        static int s_h16_cc[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (s_h16_cc[dev] == 0) {
                cudaFuncAttributes fa = {};
                s_h16_cc[dev] = (cudaFuncGetAttributes(&fa, block_scores_tc_v2_h16_cuda_kernel) == cudaSuccess &&
                                  fa.binaryVersion >= 80) ? 1 : 2;
            }
            if (s_h16_cc[dev] == 1) {
                const int64_t sc_ld = (reach + 7) & ~7;
                const uint64_t h16_bytes = ((uint64_t) nq * (uint64_t) sc_ld * sizeof(uint16_t) + 255ull) & ~255ull;
                const uint64_t pooled_max_bytes = ((uint64_t) max_blocks * (uint64_t) IDX_DIM * sizeof(uint16_t) + 255ull) & ~255ull;
                if (scratch_bytes >= h16_bytes + pooled_max_bytes) {
                    const uint64_t pooled_off = (scratch_bytes - pooled_max_bytes) & ~255ull;
                    uint16_t* h16_sc = reinterpret_cast<uint16_t*>(scratch);
                    uint32_t* pooled_f16 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + pooled_off);
                    cudaStream_t st = (cudaStream_t) stream;
                    if (pooled_prep_blocks >= 0) {
                        const int64_t conv_blocks = pooled_prep_blocks > reach ? pooled_prep_blocks : reach;
                        const int64_t n_vec8 = (conv_blocks * IDX_DIM) / 8;
                        pooled_to_f16_cuda_kernel<<<(unsigned) ((n_vec8 + 255) / 256), 256, 0, st>>>(pooled, pooled_f16, n_vec8);
                    }
                    const int64_t per = (int64_t) TCF_ITER * TCF_NB;
                    const dim3 grid((unsigned) ((nq + TCF_QT64 - 1) / TCF_QT64), (unsigned) ((reach + per - 1) / per));
                    block_scores_tc_v2_h16_cuda_kernel<<<grid, 256, 0, st>>>(pooled_f16, q_idx, steps, nq, sc_ld, reach, h16_sc);
                    block_topk_wide_h16_cuda_kernel<<<(unsigned) nq, 256, 0, st>>>(h16_sc, steps, sc_ld, cap, ids);
                    const cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_select_h16_cuda: %s\n", cudaGetErrorString(e)); std::exit(1); }
                    return true;
                }
            }
        }
    }
#endif

    const uint64_t need = qsa_lsa_scratch_bytes(nq);
    uint8_t* base = nullptr;
    if (scratch && scratch_bytes >= need) {
        base = static_cast<uint8_t*>(scratch);
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        base = static_cast<uint8_t*>(lsa_get_scratch(dev, need));
        if (!base) return false;
    }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    uint64_t* d_shortlist = reinterpret_cast<uint64_t*>(base);
    base += al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t));
    float* d_theta = reinterpret_cast<float*>(base);
    base += al16((uint64_t) nq * sizeof(float));
    int32_t* d_cnt = reinterpret_cast<int32_t*>(base);
    base += al16((uint64_t) nq * sizeof(int32_t));
    int32_t* d_fail = reinterpret_cast<int32_t*>(base);

    cudaStream_t st = (cudaStream_t) stream;
    const bool exact = qsa_lsa_exact_mode();
    const int target_cands = exact ? 1024 : 896;

    // Pass 1: Floyd-Rivest stride-24 register/SMEM threshold estimation (0 HBM score writes!)
    k_qsa_sample_threshold<<<(unsigned) nq, 256, 0, st>>>(
        pooled, q_idx, steps, max_blocks, target_cands, d_theta, d_cnt, d_fail);

    // Pass 2: Tiled scan filtering score >= theta_i - 1e-4 in registers -> global shortlist
    bool use_tc = false;
#if !defined(__HIPCC__)
    if (!exact && nq >= 8 && std::getenv("STRATA_QSA_WARP") == nullptr) {
        static int sm80_ok[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (sm80_ok[dev] == 0) {
                int maj = 0;
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
                sm80_ok[dev] = (maj >= 8) ? 1 : 2;
            }
            use_tc = (sm80_ok[dev] == 1);
        }
    }
#endif
    bool hip_wmma_used = false;
#if defined(__HIPCC__)
    if (!exact && nq >= 8 && sel_gfx12_device() && strata::core::r9700_pf_fast()) {
        int lsa_dev = -1;
        if (cudaGetDevice(&lsa_dev) != cudaSuccess) { (void) cudaGetLastError(); lsa_dev = -1; }
        static strata::core::PerDeviceScratch<_Float16> s_lsa_pf16;
        const int64_t need_f16 = reach * IDX_DIM;
        const int64_t alloc_f16 = (max_blocks > reach ? max_blocks : reach) * IDX_DIM;
        const auto lsa_res = s_lsa_pf16.ensure(
            lsa_dev, need_f16, alloc_f16,
            [&] { (void) cudaStreamSynchronize(st); },
            [](_Float16* p) { (void) cudaFree(p); },
            [](_Float16** p, int64_t elems) {
                if (cudaMalloc((void**) p, (size_t) elems * sizeof(_Float16)) == cudaSuccess) return true;
                (void) cudaGetLastError();
                return false;
            });
        if (lsa_res.ptr != nullptr) {
            const int64_t nv8 = need_f16 / 8;
            pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, lsa_res.ptr, nv8);
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            k_qsa_wmma_shortlist_r9700<<<grid, 256, 0, st>>>(
                lsa_res.ptr, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
            hip_wmma_used = true;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (use_tc) {
        const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT),
                        (unsigned) ((reach + TC2_ITER * TC_NB - 1) / (TC2_ITER * TC_NB)));
        k_qsa_tc_shortlist<<<grid, 128, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    } else
#endif
    if (!hip_wmma_used) {
        const dim3 grid((unsigned) ((reach + 255) / 256), (unsigned) nq);
        k_qsa_fp32_shortlist<<<grid, 256, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    }

    // Pass 3: 4-pass 8-bit radix cutoff on packed (ordered_fp32(score) << 32) | (~block_id)
    // On HIP, always sort ids in ascending order (even for 1-7 row tails where hip_wmma_used is false)
    // because downstream R9700 block-union kernels expect sorted per-query block lists.
#if defined(__HIPCC__)
    k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
#else
    if (exact || hip_wmma_used) {
        k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    } else {
        k_qsa_radix64_expand<false><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    }
#endif

    // Automatic on-GPU fallback for any query that overflowed/underflowed shortlist (0 D2H sync!)
    k_qsa_lsa_fallback<<<(unsigned) nq, 256, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, cap, d_fail, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// =================================================================================================
// PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): Opt-in Semantic Mutual-NN Ward Clustering
