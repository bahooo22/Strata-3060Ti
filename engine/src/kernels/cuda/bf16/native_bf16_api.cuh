// bf16: native_bf16 - the public API tail: bf16_gemv_pair_r97, bf16_gemv_fp32_mmvf_multi, bf16_gemv_fp32_mmvf and bf16_gemv_fp32_mmvf_cols.

#pragma once

bool bf16_gemv_pair_r97(const float* x, int64_t ldx,
                        const uint16_t* w1, float* y1, int64_t ldy1, int64_t n_out1,
                        const uint16_t* w2, float* y2, int64_t ldy2, int64_t n_out2,
                        int64_t n_in, int n_tok, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_bf16_wmma()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_BF16_PAIR", true);
    if (!on) return false;
    if (n_tok < strata::core::r9700_q4_dense_wmma_min_t() || n_tok > 32) return false;
    if (n_in < 256 || (n_in % 256) != 0 || n_out1 < 16 || (n_out1 % 16) != 0 || n_out2 < 16 || (n_out2 % 16) != 0)
        return false;
    if ((ldx & 3) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w1) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w2) & 15u) != 0)
        return false;
    const unsigned grid = (unsigned) ((n_out1 + n_out2) / 16);
    if (n_tok <= 16)
        bf16_gemm_wmma_mt_r97_kernel<1><<<grid, 256u, 0, (cudaStream_t) stream>>>(
            x, ldx, w1, y1, ldy1, (int) n_out1, w2, y2, ldy2, (int) n_in, n_tok);
    else
        bf16_gemm_wmma_mt_r97_kernel<2><<<grid, 256u, 0, (cudaStream_t) stream>>>(
            x, ldx, w1, y1, ldy1, (int) n_out1, w2, y2, ldy2, (int) n_in, n_tok);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) x; (void) ldx; (void) w1; (void) y1; (void) ldy1; (void) n_out1;
    (void) w2; (void) y2; (void) ldy2; (void) n_out2; (void) n_in; (void) n_tok; (void) stream;
    return false;
#endif
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > STRATA_VERIFY_MAX_T || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows (16 in a wide build), even n_in/ldx, aligned pointers");
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_bf16_wmma() &&
        n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= 64 &&
        n_in >= 256 && (n_in % 256) == 0 && n_out >= 16 && (n_out % 16) == 0 && (ldx & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0) {
        if (n_tok <= 16) {
            bf16_gemm_wmma_r97_kernel<<<(unsigned) (n_out / 16), 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, (int) n_in, n_tok);
        } else if (n_tok <= 32) {
            bf16_gemm_wmma_mt_r97_kernel<2><<<(unsigned) (n_out / 16), 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, (int) n_out, nullptr, nullptr, 0, (int) n_in, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bf16_gemm_wmma_r97_kernel<<<(unsigned) (n_out / 16), 256u, 0, (cudaStream_t) stream>>>(
                    x + (size_t) t0 * ldx, ldx, w, y + (size_t) t0 * ldy, ldy, (int) n_in, nt);
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemm_wmma_r97 launch: ") + cudaGetErrorString(result));
        return;
    }
    if (strata::core::r9700_q4_bf16_rows() && n_tok >= 4 && n_tok <= 16 && n_out >= 16 && mmvf_block_size(n_in) == 256) {
        const cudaStream_t st = (cudaStream_t) stream;
        if (strata::core::r9700_q4_bf16_lds() && n_out >= 128 && n_out <= 256) {
            if (n_out >= 256)
                launch_bf16_grp_lds_r97<2, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
            else
                launch_bf16_grp_lds_r97<1, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
        } else if (n_out >= 128) {
            launch_bf16_rows_r97<4, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
        } else {
            launch_bf16_rows_r97<2, false>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_rows_r97 launch: ") + cudaGetErrorString(result));
        return;
    }
#endif
#if STRATA_VERIFY_MAX_T > 16
    if (n_tok > 16 && n_in >= 256 && n_out >= 64) {
        static const bool router_wide = [] {
            const char* v = std::getenv("STRATA_ROUTER_WIDE");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        if (router_wide || bf16_kqp_exact()) {
            const cudaStream_t st = (cudaStream_t) stream;
            const dim3 grid((unsigned) n_out, (unsigned) ((n_tok + 15) / 16));
#define STRATA_ROUTER_WIDE_CASE(N) case N: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 16, false, true>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break
            switch (mmvf_block_size(n_in)) {
                STRATA_ROUTER_WIDE_CASE(32); STRATA_ROUTER_WIDE_CASE(64); STRATA_ROUTER_WIDE_CASE(96);
                STRATA_ROUTER_WIDE_CASE(128); STRATA_ROUTER_WIDE_CASE(160); STRATA_ROUTER_WIDE_CASE(192);
                STRATA_ROUTER_WIDE_CASE(224); STRATA_ROUTER_WIDE_CASE(256);
            }
#undef STRATA_ROUTER_WIDE_CASE
            const cudaError_t result = cudaGetLastError();
            if (result != cudaSuccess)
                throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
            return;
        }
    }
#endif
    if (n_tok >= 9 && n_tok <= STRATA_VERIFY_MAX_T && n_in >= 64 && (n_in % 64) == 0 && (n_out % 16) == 0 && n_out >= 64 &&
        (reinterpret_cast<uintptr_t>(w) & 3u) == 0 && bf16_tc_enabled()) {
        const cudaStream_t st_tc = (cudaStream_t) stream;
        const unsigned g_tc = (unsigned) ((n_out + 15) / 16);
        bool dsm_ran = false;
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (STRATA_VERIFY_MAX_T >= 16)
        const int dsm_ks = bf16_tc_dsm_ks_mode();
        if (dsm_ks > 0 && n_out <= 512 && n_in >= 1024) {
            if (n_tok <= 64) {
                dsm_ran = bf16_tc_dsm_ks_dispatch(dsm_ks, x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st_tc);
            } else {
                bool ok_all = true;
                for (int t0 = 0; t0 < n_tok && ok_all; t0 += 64) {
                    const int nt = (n_tok - t0) < 64 ? (n_tok - t0) : 64;
                    ok_all = bf16_tc_dsm_ks_dispatch(dsm_ks, x + (size_t) t0 * (size_t) ldx, ldx, w,
                                                     y + (size_t) t0 * (size_t) ldy, ldy, (int) n_in, (int) n_out, nt, st_tc);
                }
                dsm_ran = ok_all;
            }
        }
#endif
        const bool tc_ks_legacy = !dsm_ran && [] {
            const char* v = std::getenv("STRATA_BF16_TC_KS");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (dsm_ran) {
            // handled by deterministic DSM-cluster split-K above
        } else if (tc_ks_legacy && n_out <= 512 && n_in >= 1024) {
            constexpr int KS = 4;
            const unsigned z_blocks = (unsigned) ((n_tok * (int) n_out + 255) / 256);
            bf16_zero_rows_kernel<<<z_blocks, 256, 0, st_tc>>>(y, ldy, (int) n_out, n_tok);
            const unsigned gz = (unsigned) ((n_tok + 31) / 32);
            const dim3 gk(g_tc, (unsigned) KS, gz);
            if (n_tok <= 16) bf16_gemm_tc_ksplit_kernel<2, KS><<<gk, 128, 0, st_tc>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
            else if (n_tok <= 24) bf16_gemm_tc_ksplit_kernel<3, KS><<<gk, 128, 0, st_tc>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
            else bf16_gemm_tc_ksplit_kernel<4, KS><<<gk, 128, 0, st_tc>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int nt = (n_tok - t0) < 32 ? (n_tok - t0) : 32;
                const float* xp = x + (size_t) t0 * (size_t) ldx;
                float* yp = y + (size_t) t0 * (size_t) ldy;
                if (nt <= 16) bf16_gemm_tc_kernel<2><<<g_tc, 128, 0, st_tc>>>(xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
                else if (nt <= 24) bf16_gemm_tc_kernel<3><<<g_tc, 128, 0, st_tc>>>(xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
                else bf16_gemm_tc_kernel<4><<<g_tc, 128, 0, st_tc>>>(xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
            }
        }
        const cudaError_t e_tc = cudaGetLastError();
        if (e_tc != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemm_tc launch: ") + cudaGetErrorString(e_tc));
        return;
    }
    if (n_tok > 16 && n_tok <= STRATA_VERIFY_MAX_T) {
        for (int t0 = 0; t0 < n_tok; t0 += 16) {
            const int nt = (n_tok - t0) < 16 ? (n_tok - t0) : 16;
            bf16_gemv_fp32_mmvf_multi(x + (size_t) t0 * ldx, ldx, w, y + (size_t) t0 * ldy, ldy, n_in, n_out, nt, stream);
        }
        return;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    if (rows && n_out >= 64 && n_tok <= 8) {   // (the opt-in rows kernels hold 8 columns: a wider window takes the switch below)
        const int ni = (int) n_in, no = (int) n_out;
        switch (mmvf_block_size(n_in)) {
            case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
        return;
    }
    // 9..16 rows (wide builds only): one exact instantiation per row count, each row's dot independent of the others.  7 and 8
    // rows stay with the default case below, the instantiation they always had.
#if STRATA_VERIFY_MAX_T > 8
#define STRATA_MMVF_W(N, T) case T: launch_pdl(bf16_f32_mmvf_multi_kernel<N, T, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break;
#if STRATA_VERIFY_MAX_T > 12
#define STRATA_MMVF_W13(N) STRATA_MMVF_W(N, 13) STRATA_MMVF_W(N, 14) STRATA_MMVF_W(N, 15) STRATA_MMVF_W(N, 16)
#else
#define STRATA_MMVF_W13(N)
#endif
#define STRATA_MMVF_WIDE(N) \
        STRATA_MMVF_W(N, 9) STRATA_MMVF_W(N, 10) STRATA_MMVF_W(N, 11) STRATA_MMVF_W(N, 12) \
        STRATA_MMVF_W13(N)
#else
#define STRATA_MMVF_WIDE(N)
#endif
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        STRATA_MMVF_WIDE(N) \
        case 1: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 1, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        default: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
#undef STRATA_MMVF_WIDE
#ifdef STRATA_MMVF_W
#undef STRATA_MMVF_W
#endif
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define STRATA_MMVF_CASE(N) case N: \
    bf16_f32_mmvf_kernel<N><<<grid_pad(unsigned(n_out), N), N, 0, st>>>( \
        x, w, y, (int) n_in, mmvf_fast(), (int) n_out); break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_CASE(32);
        STRATA_MMVF_CASE(64);
        STRATA_MMVF_CASE(96);
        STRATA_MMVF_CASE(128);
        STRATA_MMVF_CASE(160);
        STRATA_MMVF_CASE(192);
        STRATA_MMVF_CASE(224);
        STRATA_MMVF_CASE(256);
    }
#undef STRATA_MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    const int step = (STRATA_VERIFY_MAX_T >= 16 && strata::core::r9700_q4_bf16_cols16()) ? 16 : 8;
    for (int c0 = 0; c0 < ncols; c0 += step) {
        const int nc = ncols - c0 < step ? ncols - c0 : step;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}
