// mmvq: native_mmvq_variants_q6_packed.cuh - q6_packed_mmvq

#pragma once

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const int q6_max_cols = (strata::core::r9700_q4_q6p_r97() || strata::core::kqp_amd_dec()) ? 128 : MAX_NCOLS;
#else
    const int q6_max_cols = MAX_NCOLS;
#endif
    validate_shape(n_in, ncols, 256, q6_max_cols);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (ncols > 16 && (strata::core::r9700_q4_q6p_r97() || strata::core::kqp_amd_dec())) {
        const auto& w = found->second;
        const int grid = (std::min)(w.n_out, q6p_grid());
        const std::size_t x_col_blk = std::size_t(n_in / Q8K);
        for (int c0 = 0; c0 < ncols; c0 += 32) {
            const int rem = ncols - c0;
            const int chunk = rem > 32 ? 32 : rem;
            const Q81Block* xc = x + std::size_t(c0) * x_col_blk;
            float* yc = y + std::size_t(c0) * std::size_t(n_out);
            if (chunk > 16) {
                native_q6_k_packed_r97_t32_kernel<<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(
                    w.ql, w.qh, w.sc, w.d, xc, yc, w.n_in, w.n_out, chunk, grid);
            } else {
                q6_packed_mmvq(weights, xc, yc, n_in, n_out, chunk, stream);
            }
        }
        launch_check();
        return true;
    }
#endif
#if !defined(__HIPCC__)
    if (ncols == 1 && q6_packed_w1_on()) {
        q6_packed_w1_launch<1>(found->second, static_cast<const int*>(x_q8_1), nullptr, y, s);
        launch_check();
        return true;
    }
#endif
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: q6_packed_launch<9>(found->second, x, y, s); break;
        case 10: q6_packed_launch<10>(found->second, x, y, s); break;
        case 11: q6_packed_launch<11>(found->second, x, y, s); break;
        case 12: q6_packed_launch<12>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: q6_packed_launch<13>(found->second, x, y, s); break;
        case 14: q6_packed_launch<14>(found->second, x, y, s); break;
        case 15: q6_packed_launch<15>(found->second, x, y, s); break;
        case 16: q6_packed_launch<16>(found->second, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}
