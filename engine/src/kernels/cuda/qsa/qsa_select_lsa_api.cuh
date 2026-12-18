// qsa: the public LSA indexer API functions

#pragma once


bool qsa_lsa_scan_enabled() {
    const char* v = std::getenv("STRATA_QSA_LSA_SCAN");
    if (v && v[0]) return lsa_env_truthy("STRATA_QSA_LSA_SCAN");
#if defined(__HIPCC__)
    if (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) return true;
#endif
    return lsa_env_truthy("STRATA_Q4_ARCH") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT");
}

bool qsa_lsa_exact_mode() {
    return lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
           lsa_env_truthy("STRATA_QSA_LSA_SCAN_EXACT");
}

int64_t qsa_lsa_min_blocks() {
    const char* v = std::getenv("STRATA_QSA_LSA_MIN_TOK");
#if defined(__HIPCC__)
    const int64_t dflt_tok = (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) ? 2048 : 65536;
#else
    const int64_t dflt_tok = 65536;
#endif
    int64_t min_tok = (v && v[0]) ? (int64_t) std::atoll(v) : dflt_tok;
    if (min_tok < 2048) min_tok = 2048;
    return (min_tok + R - 1) / R;
}

int64_t qsa_lsa_bucket_blocks(int64_t n_kv, int64_t max_blocks) {
    if (max_blocks <= 0) return 1;
    int64_t need = (n_kv >> 2) + 1;
    if (need < 1) need = 1;
    if (need >= max_blocks) return max_blocks;
    if (need <= 256) return max_blocks < 256 ? max_blocks : 256;
    int64_t p = 256;
    while ((p << 1) <= need) p <<= 1;
    const int64_t step = p >> 3;   // 0.125 * 2^e -> 1.000, 1.125, 1.250, ..., 2.000 * 2^e
    int64_t bucket = ((need + step - 1) / step) * step;
    if (bucket > max_blocks) bucket = max_blocks;
    return bucket;
}

uint64_t qsa_lsa_scratch_bytes(int64_t nq) {
    if (nq <= 0) return 0;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    return al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t)) +
           al16((uint64_t) nq * sizeof(float)) +
           al16((uint64_t) nq * sizeof(int32_t)) +
           al16((uint64_t) nq * sizeof(int32_t));
}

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
        strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_SEL_H16", true) &&
        scratch != nullptr && scratch_bytes >= (uint64_t) nq * (uint64_t) ((reach + 7) & ~7) * sizeof(uint16_t)) {
        const int64_t sc_ld = (reach + 7) & ~7;
        static _Float16* s_h16_pf = nullptr;
        static int64_t s_h16_pf_cap = 0;
        const int64_t conv_blocks = pooled_prep_blocks > reach ? pooled_prep_blocks : reach;
        const int64_t need_f16 = conv_blocks * IDX_DIM;
        if (need_f16 > s_h16_pf_cap) {
            if (s_h16_pf) (void) cudaFree(s_h16_pf);
            s_h16_pf = nullptr; s_h16_pf_cap = 0;
            if (cudaMalloc((void**) &s_h16_pf, (size_t) need_f16 * sizeof(_Float16)) == cudaSuccess) s_h16_pf_cap = need_f16;
            else (void) cudaGetLastError();
        }
        if (s_h16_pf != nullptr) {
            cudaStream_t st = (cudaStream_t) stream;
            if (pooled_prep_blocks >= 0) {
                const int64_t nv8 = need_f16 / 8;
                pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, s_h16_pf, nv8);
            }
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            uint16_t* h16_sc = reinterpret_cast<uint16_t*>(scratch);
            block_scores_wmma_h16_r9700_kernel<<<grid, 256, 0, st>>>(s_h16_pf, q_idx, steps, nq, sc_ld, reach, h16_sc);
            block_topk_wide_h16_r9700_kernel<<<(unsigned) nq, 256, 0, st>>>(h16_sc, steps, sc_ld, cap, ids);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_select_h16_r9700: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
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
        static _Float16* s_lsa_pf16 = nullptr;
        static int64_t s_lsa_pf16_cap = 0;
        const int64_t need_f16 = reach * IDX_DIM;
        if (need_f16 > s_lsa_pf16_cap) {
            if (s_lsa_pf16) (void) cudaFree(s_lsa_pf16);
            s_lsa_pf16 = nullptr; s_lsa_pf16_cap = 0;
            if (cudaMalloc((void**) &s_lsa_pf16, (size_t) need_f16 * sizeof(_Float16)) == cudaSuccess) s_lsa_pf16_cap = need_f16;
            else (void) cudaGetLastError();
        }
        if (s_lsa_pf16 != nullptr) {
            const int64_t nv8 = need_f16 / 8;
            pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, s_lsa_pf16, nv8);
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            k_qsa_wmma_shortlist_r9700<<<grid, 256, 0, st>>>(
                s_lsa_pf16, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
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
    if (exact || hip_wmma_used) {
        k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    } else {
        k_qsa_radix64_expand<false><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    }

    // Automatic on-GPU fallback for any query that overflowed/underflowed shortlist (0 D2H sync!)
    k_qsa_lsa_fallback<<<(unsigned) nq, 256, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, cap, d_fail, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

