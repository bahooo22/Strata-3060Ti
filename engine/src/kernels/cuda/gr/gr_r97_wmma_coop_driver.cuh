// gr: gr_r97_wmma_coop_driver.cuh - fused_gr_q8_r97_coop driver

#pragma once

static bool fused_gr_q8_r97_coop(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                 unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!(N == 2048 && HC == 4 && LR == 256)) {
        (void) a; (void) n_tok; (void) xn_scratch; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_HC_COOP", true);
    if (!on) return false;
    if (n_tok < 1 || n_tok > 32 || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    if (has_inj && a[0].q8_inject == nullptr) return false;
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
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.down_part == nullptr || scr.bar == nullptr) return false;
    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
    GrContigR97 g{a[0], has_inj, want_q8};

    if (n_tok <= 16) {
        fused_gr_coop_r97_kernel<1><<<64u, 512u, 0, st>>>(g, xn_scratch, xn_q8, scr.down_part, lo_q8, scr.bar, n_tok);
    } else {
        fused_gr_coop_r97_kernel<2><<<64u, 512u, 0, st>>>(g, xn_scratch, xn_q8, scr.down_part, lo_q8, scr.bar, n_tok);
    }
    if (stamp_buf) {
        gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    }
    if (out_q8) *out_q8 = want_q8;
    return cudaGetLastError() == cudaSuccess;
}


