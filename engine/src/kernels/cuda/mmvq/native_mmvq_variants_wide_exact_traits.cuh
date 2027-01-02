// mmvq: native_mmvq_variants_wide_exact_traits.cuh - WideExactTraits

#pragma once

#if STRATA_VERIFY_MAX_T > 8
// Opt-in STRATA_MMVQ_WIDE_EXACT=1 (default 0 = off): single-pass 0-ULP ncols = 9..16 for Q8_0, Q4_K, Q5_K, Q6_K,
// IQ4_XS via native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, TS, false> + launch_pdl.  Never instantiated when
// STRATA_VERIFY_MAX_T == 8.
template<typename F>
struct WideExactTraits {
    static constexpr bool ok = false;
    static constexpr int type = 0;
};
template<> struct WideExactTraits<SmallTraits<Q80Block, 8>> { static constexpr bool ok = true; static constexpr int type = 8; };
template<> struct WideExactTraits<Q4KTraits>                { static constexpr bool ok = true; static constexpr int type = 12; };
template<> struct WideExactTraits<Q5KTraits>                { static constexpr bool ok = true; static constexpr int type = 13; };
template<> struct WideExactTraits<Q6KTraits>                { static constexpr bool ok = true; static constexpr int type = 14; };
template<> struct WideExactTraits<IQ4XSTraits>              { static constexpr bool ok = true; static constexpr int type = 23; };

int mmvq_wide_exact_mode() {
    static const int mode = mmvq_wide_exact_parse(std::getenv("STRATA_MMVQ_WIDE_EXACT"));
    return mode;
}

template<typename F, int NCOLS>
void launch_wide_exact_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, WARPS);
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    strata::dispatch::Stats::get().note("mmvq_wide_exact");
    if (s26_tsum_on())
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>, dim3(unsigned(n_out)), threads, 0, s,
                   w, x, y, n_in, n_out, no_w2, no_y2);
    else
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>, dim3(unsigned(n_out)), threads, 0, s,
                   w, x, y, n_in, n_out, no_w2, no_y2);
}

template<typename F>
bool try_launch_wide_exact(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           cudaStream_t s) {
    if constexpr (!WideExactTraits<F>::ok) {
        (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) s;
        return false;
    } else {
        const int mode = mmvq_wide_exact_mode();
        if (!mmvq_wide_exact_eligible(mode, g_multi_exact, WideExactTraits<F>::type, ncols, MAX_NCOLS)) return false;
        switch (ncols) {
            case 9:  launch_wide_exact_n<F, 9>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 10: launch_wide_exact_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 11: launch_wide_exact_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 12: launch_wide_exact_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); return true;
#if STRATA_VERIFY_MAX_T > 12
            case 13: launch_wide_exact_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 14: launch_wide_exact_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 15: launch_wide_exact_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 16: launch_wide_exact_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); return true;
#endif
            default: return false;
        }
    }
}
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
template<int NCOLS>
static void launch_q8_0_k512_rdna2(const Q80Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const unsigned grid = unsigned((n_out + 7) / 8);
    native_mmvq_q8_0_k512_r97_kernel<NCOLS><<<dim3(grid), dim3(256), 0, s>>>(w, x, y, n_in, n_out);
}
#endif
template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        if (g_multi_exact && n_in == 512 && ncols >= 2 && ncols <= 8 && strata::core::rdna23_active()) {
            const auto* w = static_cast<const Q80Block*>(weights);
            const auto* x = static_cast<const Q81Block*>(x_q8_1);
            switch (ncols) {
                case 2: launch_q8_0_k512_rdna2<2>(w, x, y, n_in, n_out, s); return;
                case 3: launch_q8_0_k512_rdna2<3>(w, x, y, n_in, n_out, s); return;
                case 4: launch_q8_0_k512_rdna2<4>(w, x, y, n_in, n_out, s); return;
                case 5: launch_q8_0_k512_rdna2<5>(w, x, y, n_in, n_out, s); return;
                case 6: launch_q8_0_k512_rdna2<6>(w, x, y, n_in, n_out, s); return;
                case 7: launch_q8_0_k512_rdna2<7>(w, x, y, n_in, n_out, s); return;
                case 8: launch_q8_0_k512_rdna2<8>(w, x, y, n_in, n_out, s); return;
                default: break;
            }
        }
    }
    if constexpr (kR97WideDenseFmt<F>) {
        const bool r97_wide = strata::core::r9700_q4_mmvq_wide() || strata::core::kqp_amd_dec();
        const bool r97_grp  = strata::core::r9700_q4_mmvq_grp()  || strata::core::kqp_amd_dec();
        const bool r97_lds  = strata::core::r9700_q4_mmvq_lds()  || strata::core::kqp_amd_dec();
        if (ncols > 16 && g_multi_exact && r97_wide) {
            const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
            const auto* xb = static_cast<const uint8_t*>(x_q8_1);
            for (int c0 = 0; c0 < ncols; c0 += 16) {
                const int chunk = (ncols - c0 > 16) ? 16 : (ncols - c0);
                launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                                n_in, n_out, chunk, stream);
            }
            return;
        }
        constexpr bool kR97GrpFmt = std::is_same_v<F, SmallTraits<Q80Block, 8>> || std::is_same_v<F, IQ4XSTraits>;
        if (g_multi_exact && r97_wide &&
            ((ncols >= 9 && ncols <= 16) ||
             (ncols >= 4 && ncols <= 8 && ((kR97GrpFmt && r97_grp) ||
                                           (kR97LdsDenseFmt<F> && r97_lds))))) {
            switch (ncols) {
                case 4:  launch_multi_r97_wide_n<F, 4> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 5:  launch_multi_r97_wide_n<F, 5> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 6:  launch_multi_r97_wide_n<F, 6> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 7:  launch_multi_r97_wide_n<F, 7> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 8:  launch_multi_r97_wide_n<F, 8> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 9:  launch_multi_r97_wide_n<F, 9> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 10: launch_multi_r97_wide_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 11: launch_multi_r97_wide_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 12: launch_multi_r97_wide_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 13: launch_multi_r97_wide_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 14: launch_multi_r97_wide_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 15: launch_multi_r97_wide_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 16: launch_multi_r97_wide_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); return;
                default: break;
            }
        }
    }
#endif
#if STRATA_VERIFY_MAX_T > 8
    if (ncols > 8 && try_launch_wide_exact<F>(weights, x_q8_1, y, n_in, n_out, ncols, s)) return;
#endif
    // Avoid instantiating NCOLS=9..16 (which spill registers in b6_mmvq_rows_kernel / native_mmvq_multi_kernel).
    // Supported dense formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) already run single-pass ncols=9..16 in dense_i8_tc_mmvq;
    // any remaining fallback splits ncols > 8 into <= 8-column chunks (2..8 here, or single-column if rem == 1).
    if (ncols > 8) {
        const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
        const auto* xb = static_cast<const uint8_t*>(x_q8_1);
        int c0 = 0;
        while (c0 < ncols) {
            int rem = ncols - c0;
            int chunk = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
            launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                            n_in, n_out, chunk, stream);
            c0 += chunk;
        }
        return;
    }
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= MAX_NCOLS");
    }
}

