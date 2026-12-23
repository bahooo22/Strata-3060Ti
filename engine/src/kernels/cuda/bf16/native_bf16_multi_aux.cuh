// bf16: native_bf16 - the public bf16_gemv_fp32_mmvf_multi_aux: the Q4-opt aux1/multi-aux-CTA dispatch, the R9700 WMMA/rows dispatch and the STRATA_MMVF_ROWS rows fallback.

#pragma once

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
#ifdef STRATA_Q4_OPT
    if (strata::core::q4_opt_enabled() && n_tok == 1 && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && x != nullptr && w != nullptr &&
        y != nullptr && w_aux != nullptr && y_aux != nullptr && (reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
        const cudaStream_t st = (cudaStream_t) stream;
        const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
        const bool use_pdl = strata::nv8211_sm120_current();
        if (use_pdl) {
            switch (mmvf_block_size(n_in)) {
                case 32:  launch_pdl(bf16_f32_mmvf_aux1_kernel<32>,  dim3((unsigned)(no + 1)), dim3(32),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 64:  launch_pdl(bf16_f32_mmvf_aux1_kernel<64>,  dim3((unsigned)(no + 1)), dim3(64),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 96:  launch_pdl(bf16_f32_mmvf_aux1_kernel<96>,  dim3((unsigned)(no + 1)), dim3(96),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 128: launch_pdl(bf16_f32_mmvf_aux1_kernel<128>, dim3((unsigned)(no + 1)), dim3(128), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 160: launch_pdl(bf16_f32_mmvf_aux1_kernel<160>, dim3((unsigned)(no + 1)), dim3(160), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 192: launch_pdl(bf16_f32_mmvf_aux1_kernel<192>, dim3((unsigned)(no + 1)), dim3(192), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 224: launch_pdl(bf16_f32_mmvf_aux1_kernel<224>, dim3((unsigned)(no + 1)), dim3(224), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                default:  launch_pdl(bf16_f32_mmvf_aux1_kernel<256>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
            }
        } else {
            switch (mmvf_block_size(n_in)) {
                case 32:  bf16_f32_mmvf_aux1_kernel<32><<<(unsigned)(no + 1), 32, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 64:  bf16_f32_mmvf_aux1_kernel<64><<<(unsigned)(no + 1), 64, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 96:  bf16_f32_mmvf_aux1_kernel<96><<<(unsigned)(no + 1), 96, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 128: bf16_f32_mmvf_aux1_kernel<128><<<(unsigned)(no + 1), 128, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 160: bf16_f32_mmvf_aux1_kernel<160><<<(unsigned)(no + 1), 160, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 192: bf16_f32_mmvf_aux1_kernel<192><<<(unsigned)(no + 1), 192, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                case 224: bf16_f32_mmvf_aux1_kernel<224><<<(unsigned)(no + 1), 224, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
                default:  bf16_f32_mmvf_aux1_kernel<256><<<(unsigned)(no + 1), 256, 0, st>>>(x, w, y, w_aux, y_aux, ni, no, f); break;
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_aux1 launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
#ifdef STRATA_Q4_OPT
    const int aux_max_t =
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        strata::core::r9700_q4_active() ? 16 : 8;
#else
        8;
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_router_wmma() &&
        n_in == 2048 && n_out == 256 && n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= 64 && (ldx & 3) == 0 &&
        x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0) {
        if (n_tok <= 16) {
            bf16_router_wmma_r97_kernel<<<17u, 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_tok);
        } else if (n_tok <= 32) {
            bf16_router_wmma_mt_r97_kernel<2><<<17u, 256u, 0, (cudaStream_t) stream>>>(
                x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bf16_router_wmma_r97_kernel<<<17u, 256u, 0, (cudaStream_t) stream>>>(
                    x + (size_t) t0 * ldx, ldx, w, y + (size_t) t0 * ldy, ldy, w_aux, y_aux + (size_t) t0 * ldy_aux, ldy_aux, nt);
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_router_wmma_r97 launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_bf16_rows() && n_tok >= 4 && n_tok <= 32 && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 &&
        (ldx & 1) == 0 && x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && mmvf_block_size(n_in) == 256) {
        const cudaStream_t st = (cudaStream_t) stream;
        for (int t0 = 0; t0 < n_tok; t0 += 16) {
            const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
            const float* xs = x + (size_t) t0 * ldx;
            float* ys = y + (size_t) t0 * ldy;
            float* yas = y_aux + (size_t) t0 * ldy_aux;
            if (nt >= 4 && strata::core::r9700_q4_bf16_lds()) {
                if (n_out >= 256)
                    launch_bf16_grp_lds_r97<2, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
                else
                    launch_bf16_grp_lds_r97<1, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
            } else if (nt >= 4 && n_out >= 128) {
                launch_bf16_rows_r97<4, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
            } else if (nt >= 4) {
                launch_bf16_rows_r97<2, true>(xs, ldx, w, ys, ldy, (int) n_in, (int) n_out, nt, st, w_aux, yas, ldy_aux);
            } else {
                const int f = mmvf_fast();
                switch (nt) {
                    case 1: bf16_f32_mmvf_aux1_kernel<256><<<(unsigned)(n_out + 1), 256, 0, st>>>(xs, w, ys, w_aux, yas, (int) n_in, (int) n_out, f); break;
                    case 2: bf16_f32_mmvf_multi_aux_cta_kernel<256, 2><<<(unsigned)(n_out + 1), 256, 0, st>>>(xs, ldx, w, ys, ldy, w_aux, yas, ldy_aux, (int) n_in, (int) n_out, f); break;
                    default: bf16_f32_mmvf_multi_aux_cta_kernel<256, 3><<<(unsigned)(n_out + 1), 256, 0, st>>>(xs, ldx, w, ys, ldy, w_aux, yas, ldy_aux, (int) n_in, (int) n_out, f); break;
                }
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_rows_r97_aux launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
    if (strata::core::q4_opt_enabled() && !rows && n_tok >= 2 && n_tok <= aux_max_t && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && (ldx & 1) == 0 &&
        x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && mmvf_block_size(n_in) == 256) {
        // the multi kernel's layout with n_out + 1 CTAs: block n_out computes w_aux -> y_aux
        const cudaStream_t st = (cudaStream_t) stream;
        const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
        const bool use_pdl = strata::nv8211_sm120_current();
        if (use_pdl) {
            switch (n_tok) {
                case 2: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 2>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 3: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 3>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 4: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 4>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 5: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 5>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 6: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 6>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 7: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 7>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 8: launch_pdl(bf16_f32_mmvf_multi_aux_cta_kernel<256, 8>, dim3((unsigned)(no + 1)), dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
            }
        } else {
            switch (n_tok) {
                case 2: bf16_f32_mmvf_multi_aux_cta_kernel<256, 2><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 3: bf16_f32_mmvf_multi_aux_cta_kernel<256, 3><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 4: bf16_f32_mmvf_multi_aux_cta_kernel<256, 4><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 5: bf16_f32_mmvf_multi_aux_cta_kernel<256, 5><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 6: bf16_f32_mmvf_multi_aux_cta_kernel<256, 6><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 7: bf16_f32_mmvf_multi_aux_cta_kernel<256, 7><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 8: bf16_f32_mmvf_multi_aux_cta_kernel<256, 8><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                case 9: bf16_f32_mmvf_multi_aux_cta_kernel<256, 9> <<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 10: bf16_f32_mmvf_multi_aux_cta_kernel<256, 10><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 11: bf16_f32_mmvf_multi_aux_cta_kernel<256, 11><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 12: bf16_f32_mmvf_multi_aux_cta_kernel<256, 12><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 13: bf16_f32_mmvf_multi_aux_cta_kernel<256, 13><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 14: bf16_f32_mmvf_multi_aux_cta_kernel<256, 14><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 15: bf16_f32_mmvf_multi_aux_cta_kernel<256, 15><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 16: bf16_f32_mmvf_multi_aux_cta_kernel<256, 16><<<(unsigned)(no + 1), 256, 0, st>>>(x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
#endif
            }
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux_cta launch: ") + cudaGetErrorString(result));
        return true;
    }
#endif
#if STRATA_VERIFY_MAX_T > 8
    {
        const bool wide_on = strata::core::wide_lfuse_16_enabled();
        const bool tc_on = wide_on && bf16_tc_enabled();
        if (strata::core::wide_lfuse_16_aux_eligible(
                wide_on, !rows, !tc_on,
                n_tok, STRATA_VERIFY_MAX_T, n_out, n_in, ldx, mmvf_block_size(n_in)) &&
            x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
            (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(w) & 3u) == 0 &&
            (reinterpret_cast<uintptr_t>(w_aux) & 3u) == 0) {
            const cudaStream_t st = (cudaStream_t) stream;
            const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
            const dim3 grid((unsigned) (no + 1), (unsigned) strata::core::wide_lfuse_16_token_tiles(n_tok));
            if (strata::nv8211_sm120_current()) {
                launch_pdl(bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8>, grid, dim3(256), 0, st,
                           x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, f);
            } else {
                bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8><<<grid, 256, 0, st>>>(
                    x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, n_tok, f);
            }
            const cudaError_t result = cudaGetLastError();
            if (result != cudaSuccess)
                throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux_wide launch: ") + cudaGetErrorString(result));
            return true;
        }
        if (strata::core::wide_lfuse_16_tc_defer_eligible(
                wide_on, !rows, tc_on,
                n_tok, STRATA_VERIFY_MAX_T, n_out, n_in, ldx, ldy_aux) &&
            x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
            (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
            (reinterpret_cast<uintptr_t>(w) & 3u) == 0 &&
            (reinterpret_cast<uintptr_t>(w_aux) & 3u) == 0) {
            // Default SM80+ STRATA_BF16_TC=1: keep exact stock TC router + stock scalar aux gate on L2-hot x,
            // returning true so shared_expert_multi skips launch_sigmoid_scale_rows and combine kind 3 folds it (0-ULP).
            bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, n_tok, stream);
            bf16_gemv_fp32_mmvf_multi(x, ldx, w_aux, y_aux, ldy_aux, n_in, 1, n_tok, stream);
            return true;
        }
    }
#endif
    // exactly the conditions under which both calls would take the rows / multi kernels at the same block size
    if (!rows || n_out < 64 || n_tok < 2 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int ni = (int) n_in, no = (int) n_out;
    switch (mmvf_block_size(n_in)) {
        case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
    }
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux launch: ") + cudaGetErrorString(result));
    return true;
}
