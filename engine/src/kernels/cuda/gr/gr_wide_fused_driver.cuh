// gr: gr_wide_fused_driver.cuh - fused_gr_q8_wide driver

#pragma once

static bool fused_gr_q8_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                             unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
#if defined(__HIPCC__)
    if (!strata::core::r9700_q4_hc_wide() || n_tok < strata::core::r9700_q4_hc_wide_min_t() || n_tok > 64) return false;
#else
    if (!hc_wide_enabled() || n_tok <= kFusedGrMaxT || n_tok > 64) return false;
#endif
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr ||
        (D % 32) != 0 || (LR % 32) != 0 || (N % 256) != 0 || !dense_i8_tc_supported() || !dense_i8_tc_type_ok(8)) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)   // hc_soa128_lookup is CUDA-only (the R9700 HIP branch reaches here)
    // Wide AoS kernels (n_tok > 8, e.g. W64 / B >= 9) expect AoS Q8_0 weights; reject SoA128-repacked pointers
    // so fused_gr_read_multi cleanly slices through the 8-token SoA128 path instead of reading SoA bytes as FP16 scales.
    if (hc_soa128_lookup(a[0].q8_down) != 0 || hc_soa128_lookup(a[0].q8_up) != 0) return false;
#endif
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.u_buf == nullptr) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    static const int down_ks_env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE_DOWN_KS");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
#if defined(__HIPCC__)
    (void) down_ks_env;
    const bool use_down_ks = false;
#else
    static const bool down_ks_sm80_bin = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_down_q8_ksplit_kernel<8, 1, 2>) == cudaSuccess && fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    int dev_cc_maj = 0;
    const bool use_down_ks = down_ks_env != 0 && down_ks_sm80_bin && scr.down_part != nullptr &&
                             (((uintptr_t) a[0].q8_down & 15u) == 0) &&
                             ((D / 32) % (kWideDownKS * 8) == 0) &&
                             cudaDeviceGetAttribute(&dev_cc_maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             strata::cc_major_of(dev_cc_maj) >= 8;
#endif

    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 16
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        const bool inj_align_ok = !has_inj ||
            (a[0].q8_inject != nullptr ? (((uintptr_t) a[0].q8_inject & 15u) == 0)
                                       : (((uintptr_t) a[0].w_inject & 15u) == 0));
        const bool up_align_ok = (((uintptr_t) a[0].q8_up & 15u) == 0);
        const int fused_mode = (use_down_ks && inj_align_ok && up_align_ok) ? hc_wide_fused_mode() : 0;
        if (fused_mode > 0) {
            gr_wide_norm_q8_smem_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
                a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
                a[0].rs, xn_scratch, xn_q8);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
            const uint8_t* q8_inj_p = has_inj ? a[0].q8_inject : nullptr;
            const uint16_t* bf_inj_p = has_inj ? a[0].w_inject : nullptr;
            // KS=8 across all T=9..64 (0-ULP bit-exact lo vs gr_wide_down_q8_ksplit_kernel!) with multi-CTA
            // folded inject split (ceil(n_tok/16) CTAs/ks -> 160 CTAs = 1 wave at T=64, max 2 tokens/warp!).
            const int inj_ctas = has_inj ? ((n_tok + 15) / 16) : 0;
            const dim3 gd((unsigned) (LR / 16 + inj_ctas), (unsigned) kWideDownKS, 1u);
            if (n_tok <= 16)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 2, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 24)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 3, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 32)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<4, 2, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            launch_pdl(gr_wide_silu_inj_q8_pdl_kernel<8>, dim3((unsigned) n_tok), dim3(256), 0, st,
                       a[0].lo, scr.down_part, n_tok, lo_q8, has_inj ? a[0].inject_out : nullptr);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            auto* q8_dst = want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr;
            // T<=16 & T>32: double-buffered up_mix_32 (beat up_mix_16 at T=12/16 by -0.09/-0.02 ms in #376);
            // T=17..32: up_mix_16 (128 CTAs = 1 wave) unless fused_mode==2 forces up_mix_32.
            if (n_tok > 16 && n_tok <= 32 && fused_mode != 2) {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 15) / 16));
                launch_pdl(gr_wide_up_mix_q8_pdl_16_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            } else {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 31) / 32));
                launch_pdl(gr_wide_up_mix_q8_pdl_32_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            }
            if (out_q8) *out_q8 = want_q8;
            return true;
        }
    }
#endif
    gr_wide_norm_q8_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
        a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
        a[0].rs, xn_scratch, xn_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
#if !defined(__HIPCC__)
    if (use_down_ks) {
        const dim3 gd((unsigned) ((LR + 15) / 16), (unsigned) kWideDownKS);
        if (n_tok <= 16) gr_wide_down_q8_ksplit_kernel<8, 1, 2><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 24) gr_wide_down_q8_ksplit_kernel<8, 1, 3><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 32) gr_wide_down_q8_ksplit_kernel<8, 1, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else gr_wide_down_q8_ksplit_kernel<4, 2, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
    } else
#endif
    {
        if (!dense_i8_tc_mmvq(8, a[0].q8_down, scr.xn_q8, a[0].lo, D, LR, n_tok, stream))
            throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_down) failed after residual update");
    }
    if (has_inj) {
        gr_wide_inject_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
            xn_scratch, a[0].q8_inject, a[0].w_inject, a[0].inject_out, n_tok);
    }
    gr_wide_silu_q8_kernel<<<(unsigned) n_tok, 256, 0, st>>>(a[0].lo, use_down_ks ? scr.down_part : nullptr, n_tok, lo_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    if (!dense_i8_tc_mmvq(8, a[0].q8_up, scr.lo_q8, scr.u_buf, LR, D, n_tok, stream))
        throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_up) failed after residual update");
    gr_wide_mix_q8_kernel<<<dim3(N / 256, (unsigned) n_tok), 256, 0, st>>>(
        xn_scratch, scr.u_buf, a[0].mixed, want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr);
    if (out_q8) *out_q8 = want_q8;
    return true;
}

