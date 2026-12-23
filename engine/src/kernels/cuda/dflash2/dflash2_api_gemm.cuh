// dflash2: the df2_gemm dispatcher - the Q8/Q4 variant switch, the TC/GFX12 opt-ins and the launch_pdl cases.

#pragma once

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1) throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
    if (ncols > 8) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        int dev = 0;
        if (g_gemm_variant == 0 && (rows & 15) == 0 && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            const dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 63) / 64));
            if (mats[0].q4) {
                gemm_batch_tc_kernel<true><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm4_batch_tc");
            } else {
                gemm_batch_tc_kernel<false><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm8_batch_tc");
            }
            return;
        }
#endif
#if defined(__HIP_PLATFORM_AMD__)
        if (g_gemm_variant == 0 && (rows & 15) == 0 &&
            strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_GEMM_WMMA", true) && df2_attn_wmma_g12_enabled()) {
            if (ncols <= 16) {
                if (mats[0].q4) {
                    gemm_tc_gfx12_kernel<true, 16><<<dim3((unsigned) (rows / 16), 1u), 128, 0, st>>>(
                        segs, xqp, xd, n_in, ncols);
                    check("gemm4_tc_gfx12_c16");
                } else {
                    gemm_tc_gfx12_kernel<false, 16><<<dim3((unsigned) (rows / 16), 1u), 128, 0, st>>>(
                        segs, xqp, xd, n_in, ncols);
                    check("gemm8_tc_gfx12_c16");
                }
            } else {
                const dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 31) / 32));
                if (mats[0].q4) {
                    gemm_tc_gfx12_kernel<true, 32><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                    check("gemm4_tc_gfx12_c32");
                } else {
                    gemm_tc_gfx12_kernel<false, 32><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                    check("gemm8_tc_gfx12_c32");
                }
            }
            return;
        }
#endif
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc);
        }
        return;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    static const bool tc_gemm_env = [] {
        const char* e = std::getenv("STRATA_DF2_GEMM_TC");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (g_gemm_variant == 0 && (rows & 15) == 0 && (prefer_tc || (tc_gemm_env && ncols >= 2 && rows >= 1024))) {
        int dev = 0;
        if (df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            if (mats[0].q4) {
                launch_pdl(gemm_tc_kernel<true>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm4_tc");
            } else {
                launch_pdl(gemm_tc_kernel<false>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm8_tc");
            }
            return;
        }
    }
#else
    (void) prefer_tc;
#endif
    if (mats[0].q4) {   // the Q4_0 pack: 4 warps a block when the rows allow, else 2; the rows-a-warp variants (bitwise the same results) by matrix size
        static const int tune4 = [] { const char* e = std::getenv("STRATA_DF2_GEMM4"); return e ? std::atoi(e) : 0; }();   // 0: the table; 1: 8 rows a warp as before; 10 and up: that variant for every matrix (bench / A/B)
        int v4 = g_gemm_variant != 0 ? g_gemm_variant : tune4 >= 10 ? tune4 : tune4 != 0 ? 1 : DF2_Q4_AUTO(rows);
#if defined(__HIP_PLATFORM_AMD__)
        if (g_gemm_variant == 0 && tune4 == 0 && df2_attn_wmma_g12_enabled() && (rows % 16) == 0 &&
            strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_GEMM_WMMA_C8", false)) {
            gemm_tc_gfx12_kernel<true, 8><<<dim3((unsigned) (rows / 16), 1u), 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            check("gemm4_tc_gfx12_c8");
            return;
        }
        if (g_gemm_variant == 0 && tune4 == 0 && df2_attn_wmma_g12_enabled() && (rows % 4) == 0) {
            // Measured fastest Q4_0 variant on gfx1201 (W=2, R=2, UNR=1: 0 VGPR spills, 1.476ms un-graphed / ~1.0ms graphed).
            v4 = 26;
        }
#endif
#define DF2_ROWS4_CASE(V, W, R, U) case V: launch_pdl(gemm4_rows_kernel<W, R, U>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
#if STRATA_DF2_G4X
        // 50 = gemm4_lds_pf_kernel<8, 1, 4> on 120 blocks (n_in 2048 only), 51 = gemm4_lds_kernel<8, 2, 4> on 80 blocks;
        // both hold the activations in LDS (8 x n_in codes + 8 x n_in / 32 scales = 9 x n_in bytes, at most 64 KiB)
        if ((v4 == 50 && n_in == 2048) || (v4 == 51 && n_in % 512 == 0 && (size_t) 9 * n_in <= 65536)) {
            const size_t lds = (size_t) 8 * n_in + (size_t) 8 * (n_in / 32) * 4;
            if (v4 == 50) gemm4_lds_pf_kernel<8, 1, 4><<<120, 256, lds, st>>>(segs, xqp, xd, ncols, rows);
            else gemm4_lds_kernel<8, 2, 4><<<80, 256, lds, st>>>(segs, xqp, xd, n_in, ncols, rows / 8 * 4);
            check("gemm4_lds");
            return;
        }
#endif
        if (v4 == 50 || v4 == 51) v4 = n_in > 4096 ? 26 : 21;   // a shape they do not fit, or a CUDA build: the same results
        switch (v4) {
            DF2_ROWS4_CASE(10, 4, 4, 2)
            DF2_ROWS4_CASE(11, 4, 2, 2)
            DF2_ROWS4_CASE(12, 4, 1, 2)
            DF2_ROWS4_CASE(13, 8, 2, 2)
            DF2_ROWS4_CASE(14, 8, 1, 2)
            DF2_ROWS4_CASE(15, 4, 2, 4)
            DF2_ROWS4_CASE(16, 4, 1, 4)
            DF2_ROWS4_CASE(17, 2, 2, 2)
            DF2_ROWS4_CASE(18, 8, 1, 4)
            DF2_ROWS4_CASE(19, 4, 4, 4)
            DF2_ROWS4_CASE(20, 4, 1, 8)
            DF2_ROWS4_CASE(21, 8, 1, 8)
            DF2_ROWS4_CASE(22, 8, 2, 4)
            DF2_ROWS4_CASE(23, 2, 1, 4)
            DF2_ROWS4_CASE(24, 1, 2, 2)
            DF2_ROWS4_CASE(25, 1, 4, 2)
            DF2_ROWS4_CASE(26, 2, 2, 1)
            DF2_ROWS4_CASE(27, 2, 4, 2)
            DF2_ROWS4_CASE(28, 1, 1, 2)
            DF2_ROWS4_CASE(29, 1, 2, 4)
            DF2_ROWS4_CASE(30, 2, 2, 4)
            DF2_ROWS4_CASE(31, 1, 1, 1)
            DF2_ROWS4_CASE(32, 1, 1, 4)
            DF2_ROWS4_CASE(33, 1, 1, 8)
            DF2_ROWS4_CASE(34, 2, 1, 2)
            DF2_ROWS4_CASE(35, 4, 1, 2)
            DF2_ROWS4_CASE(36, 4, 2, 1)
            DF2_ROWS4_CASE(37, 8, 2, 1)
            DF2_ROWS4_CASE(38, 2, 1, 1)
            DF2_ROWS4_CASE(39, 4, 1, 1)
            DF2_ROWS4_CASE(40, 1, 2, 1)
            DF2_ROWS4_CASE(41, 1, 4, 1)
            DF2_ROWS4_CASE(42, 2, 4, 1)
            DF2_ROWS4_CASE(43, 4, 4, 1)
            DF2_ROWS4_CASE(44, 8, 1, 1)
            DF2_ROWS4_CASE(45, 1, 8, 1)
            case 2: launch_pdl(gemm4_kernel<2>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
            default: if (rows % 32 == 0) launch_pdl(gemm4_kernel<4>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                     else launch_pdl(gemm4_kernel<2>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols);
                     break;
        }
        check("gemm4");
        return;
    }
    static const int tune = [] { const char* e = std::getenv("STRATA_DF2_GEMM"); return e ? std::atoi(e) : 1; }();   // 1 (default): auto table by matrix size, bitwise the same results; 0: legacy 8 rows a warp (gemm8_kernel); 2..26: force that variant for every matrix
    const int variant = g_gemm_variant != 0       ? g_gemm_variant
                        : tune == 0               ? (rows % 32 == 0 ? 1 : 2)
                        : tune >= 2 && tune <= 26 ? tune
                                                  : df2_q8_auto(rows);
#define DF2_ROWS_CASE(V, W, R, U) case V: launch_pdl(gemm_rows_kernel<W, R, U>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
    switch (variant) {
        DF2_ROWS_CASE(10, 4, 4, 2)
        DF2_ROWS_CASE(11, 4, 2, 2)
        DF2_ROWS_CASE(12, 4, 1, 2)
        DF2_ROWS_CASE(13, 8, 2, 2)
        DF2_ROWS_CASE(14, 8, 1, 2)
        DF2_ROWS_CASE(15, 4, 2, 4)
        DF2_ROWS_CASE(16, 4, 1, 4)
        DF2_ROWS_CASE(17, 2, 2, 2)
        DF2_ROWS_CASE(18, 8, 1, 4)
        DF2_ROWS_CASE(19, 4, 4, 4)
        DF2_ROWS_CASE(20, 4, 1, 8)
        DF2_ROWS_CASE(21, 8, 1, 8)
        DF2_ROWS_CASE(22, 8, 2, 4)
        DF2_ROWS_CASE(23, 2, 1, 4)
        DF2_ROWS_CASE(24, 1, 1, 2)
        DF2_ROWS_CASE(25, 1, 1, 4)
        DF2_ROWS_CASE(26, 1, 1, 8)
        case 3: launch_pdl(gemm8_kernel<2, false>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 4: launch_pdl(gemm8_kernel<1, true, 2>, dim3(rows / 8), dim3(32), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 5: launch_pdl(gemm8_kernel<2, true, 1>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 6: launch_pdl(gemm8_kernel<2, true, 4>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 7: launch_pdl(gemm8_kernel<4, true, 4>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 8: launch_pdl(gemm8_kernel<8, true, 2>, dim3(rows / 64), dim3(256), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 9: launch_pdl(gemm8_kernel<4, false>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 2: launch_pdl(gemm8_kernel<2, true>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;   // 16 rows a block: every n_out is a multiple of 16
        default: launch_pdl(gemm8_kernel<4, true>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
    }
    check("gemm8");
}

