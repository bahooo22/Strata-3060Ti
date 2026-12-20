// vhead: part of the vhead_bitplane monolith: the host side: the support query, the env cache, the RTX30 zone, the dispatch guards and the launch entries, closing the strata::kernels namespace (monolith lines 943-1207)
// vhead_bitplane_host.cuh - part of the vhead_bitplane monolith: the host side: the support query, the env cache, the RTX30 zone, the dispatch guards and the launch entries, closing the strata::kernels namespace (monolith lines 943-1207)

#pragma once


bool vhead_bitplane_supported() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::core::r9700_q4_active() || strata::core::kqp_r9700_active() || strata::core::kqp_strix_active();
#else
    return current_cc() >= 80;
#endif
}

bool vhead_bitplane_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_VHEAD_BITPLANE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return vhead_bitplane_supported();
    // Auto-enable under STRATA_KQP_R9700=1 or STRATA_KQP_STRIX=1 (0-ULP exact 2-stage WMMA bit-plane argmax).
    if ((strata::core::kqp_r9700_active() || strata::core::kqp_strix_active()) &&
        strata::core::kqp_amd_head() && vhead_bitplane_supported()) {
        return true;
    }
    // Auto-enable under STRATA_R9700_Q4=1 on Radeon AI PRO R9700 (gfx1201, >=30 GiB).
    if (strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_VHEAD", true) &&
        vhead_bitplane_supported()) {
        return true;
    }
    // Auto-enable under STRATA_BW_Q4=1 (when not disabled by STRATA_BW_Q4_BITPLANE=0) on >=28 GiB Blackwell cards.
    if (strata::core::bw_q4_active() && strata::core::bw_q4_sub_enabled("STRATA_BW_Q4_BITPLANE", true) &&
        vhead_bitplane_supported()) {
        const auto prof = strata::core::bw_q4_current_profile();
        return prof.vram_bytes >= 28ULL * strata::core::kBwGiB;
    }
#ifdef STRATA_RTX30_CUDA
    // Auto-enable at head load under STRATA_RTX30_Q4=1 / _EXACT=1 on >=28 GiB sm_86 cards (RTX A6000 48 GB);
    // 24 GiB sm_86 cards (RTX 3090 / 3090 Ti) lazily enable via NativeHead::ensure_bitplane() only when 100% resident.
    if (strata::core::rtx30_q4_active() &&
        strata::core::rtx30_q4_card_info().vram_bytes >= 28ULL * strata::core::kRtx30GiB &&
        strata::core::rtx30_q4_feature_exact("STRATA_RTX30_Q4_VHEAD", true) &&
        vhead_bitplane_supported()) {
        return true;
    }
#endif  // STRATA_RTX30_CUDA
    return false;
}

BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out) {
    if (!vhead_bitplane_supported() || d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0)
        return nullptr;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K)
        return nullptr;

    auto* h = new BitplaneHeadHandle();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = (n_out + 15) >> 4;
    h->nb32 = n_in >> 5;
    h->raw_w = d_weights;

    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    h->rows_cap = vhead_rows_cap();
    const size_t scratch_xnorm = (size_t) h->rows_cap * sizeof(float);
    const size_t scratch_xnorm_sb = (size_t) h->rows_cap * (size_t) kRhoGroups * sizeof(float);
    const size_t scratch_xsum = (size_t) h->rows_cap * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = (size_t) h->rows_cap * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) h->rows_cap * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_seed = (size_t) h->rows_cap * sizeof(unsigned long long);
    const size_t scratch_best = (size_t) h->rows_cap * sizeof(unsigned long long);

    bool ok = cudaMalloc(&h->hi_tiled, hi_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_tiled, d_bytes) == cudaSuccess &&
              (!has_off || cudaMalloc(&h->m_tiled, m_bytes) == cudaSuccess) &&
              cudaMalloc(&h->rho_sb, rho_bytes) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm, scratch_xnorm) == cudaSuccess &&
              cudaMalloc(&h->d_x_norm_sb, scratch_xnorm_sb) == cudaSuccess &&
              cudaMalloc(&h->d_x_sum, scratch_xsum) == cudaSuccess &&
              cudaMalloc(&h->d_max_lo, scratch_maxlo) == cudaSuccess &&
              cudaMalloc(&h->d_tile_hi, scratch_tilehi) == cudaSuccess &&
              cudaMalloc(&h->d_seed_best, scratch_seed) == cudaSuccess &&
              cudaMalloc(&h->d_best, scratch_best) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + rho_bytes + scratch_xnorm + scratch_xnorm_sb +
                     scratch_xsum + scratch_maxlo + scratch_tilehi + scratch_seed + scratch_best;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_r97_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                              h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        repack_q45_k_r97_kernel<false><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                      h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        repack_q45_k_r97_kernel<true><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                     h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else {
        repack_q6_k_r97_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                              h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    }
#elif !defined(__HIPCC__)
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ4_K) {
        repack_q45_k_tiled_kernel<false><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                        h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else if (ggml_type == kTypeQ5_K) {
        repack_q45_k_tiled_kernel<true><<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                       h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, n_in, n_out);
    } else {
        repack_q6_k_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                h->hi_tiled, h->d_tiled, h->rho_sb, n_in, n_out);
    }
#endif
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    return h;
}

void vhead_bitplane_destroy(BitplaneHeadHandle* h) {
    if (h == nullptr) return;
    if (h->hi_tiled) cudaFree(h->hi_tiled);
    if (h->d_tiled) cudaFree(h->d_tiled);
    if (h->m_tiled) cudaFree(h->m_tiled);
    if (h->rho_sb) cudaFree(h->rho_sb);
    if (h->d_x_norm) cudaFree(h->d_x_norm);
    if (h->d_x_norm_sb) cudaFree(h->d_x_norm_sb);
    if (h->d_x_sum) cudaFree(h->d_x_sum);
    if (h->d_max_lo) cudaFree(h->d_max_lo);
    if (h->d_tile_hi) cudaFree(h->d_tile_hi);
    if (h->d_seed_best) cudaFree(h->d_seed_best);
    if (h->d_best) cudaFree(h->d_best);
    delete h;
}

size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h) {
    return h ? h->total_bytes : 0;
}

bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream,
                           uint32_t* out_nonfinite, int nonfinite_stride) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1)
        return false;
    if (T > h->rows_cap) {
        const size_t row_bytes = (size_t) (h->n_in >> 5) * sizeof(Q81Block);
        const auto* xb = reinterpret_cast<const uint8_t*>(x_q8_1);
        for (int t0 = 0; t0 < T; t0 += h->rows_cap) {
            const int nt = (T - t0 > h->rows_cap) ? h->rows_cap : (T - t0);
            uint32_t* nf_p = (out_nonfinite != nullptr && nonfinite_stride > 0)
                                 ? (out_nonfinite + (size_t) t0 * (size_t) nonfinite_stride)
                                 : nullptr;
            if (!vhead_bitplane_argmax(h, xb + (size_t) t0 * row_bytes, nt, out_tokens + t0, stream, nf_p, nonfinite_stride))
                return false;
        }
        return true;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const bool is_q6k = (h->type == kTypeQ6_K);
    const bool has_off = (h->type == kTypeQ4_K || h->type == kTypeQ5_K);

    vhead_prep_kernel<<<(unsigned) T, 128, 0, s>>>(xq, h->n_in, T, h->d_x_norm, h->d_x_norm_sb,
                                                   h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);

    const unsigned grid_s1 = (unsigned) ((h->n_tiles + 3) / 4);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (T <= 16) {
        if (is_q6k) {
            vhead_stage1_r97_kernel<1, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        } else if (has_off) {
            vhead_stage1_r97_kernel<2, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        } else {
            vhead_stage1_r97_kernel<0, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        }
    } else if (T <= 32) {
        if (is_q6k) {
            vhead_stage1_r97_kernel<1, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        } else if (has_off) {
            vhead_stage1_r97_kernel<2, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        } else {
            vhead_stage1_r97_kernel<0, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        }
    } else {
        if (is_q6k) {
            vhead_stage1_r97_kernel<1, 4><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        } else if (has_off) {
            vhead_stage1_r97_kernel<2, 4><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        } else {
            vhead_stage1_r97_kernel<0, 4><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                  h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                  h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        }
    }
#elif !defined(__HIPCC__)
    const int ntiles = T <= 8 ? 1 : 2;
    if (is_q6k) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<1, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<1, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else if (has_off) {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<2, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<2, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else {
        if (ntiles == 1)
            vhead_stage1_tc_kernel<0, 1><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vhead_stage1_tc_kernel<0, 2><<<grid_s1, 128, 0, s>>>(h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq,
                                                                 h->d_x_norm_sb, h->d_x_sum, h->n_in, h->n_out, T,
                                                                 h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    }
#endif

    const dim3 grid_s2(32u, (unsigned) T);
    if (h->type == kTypeQ6_K) {
        vhead_eval_seed_kernel<kTypeQ6_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ6_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ4_K) {
        vhead_eval_seed_kernel<kTypeQ4_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ4_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ5_K) {
        vhead_eval_seed_kernel<kTypeQ5_K><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ5_K><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else {
        vhead_eval_seed_kernel<kTypeQ8_0><<<(unsigned) T, 32, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vhead_stage2_tiles_kernel<kTypeQ8_0><<<grid_s2, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    }
    // 32 threads up to 32 rows, as in 0.2.33
    vhead_extract_tokens_kernel<<<1, (T > 32 ? BitplaneHeadHandle::kMaxT : 32), 0, s>>>(h->d_best, h->d_x_norm, T, out_tokens, out_nonfinite, nonfinite_stride);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
