// gr: fused_gr_gr_read_planned.cuh - fused_gr_read_planned

#pragma once

bool fused_gr_read_planned(cuda_provider::GrSchedule schedule,const FusedGrArgs* a,int n_tok,
                          float* xn_scratch,void* stream,unsigned long long* stamp_buf,int stamp_i0) {
    (void)schedule;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    // the same bits in fewer launches (hc_read.cu); off unless STRATA_HC_FAST / STRATA_HC_WIDE is set, and not under the stage profiler
    if (stamp_buf == nullptr && a != nullptr) {
        bool q8_hc = false;
        if (a[0].q8_down != nullptr && hc_q8_tc_mode() == 1 && !fused_gr_hc_soa128_enabled() && hc_read_q8(a, n_tok, xn_scratch, stream, &q8_hc)) {
            strata::core::sm120_fill::hit(n_tok <= 8 ? strata::core::sm120_fill::kHcFast : strata::core::sm120_fill::kHcWide);
            return q8_hc;
        }
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= kFusedGrWideT && a != nullptr && xn_scratch != nullptr &&
        (strata::core::r9700_q4_hc_wmma() || strata::core::r9700_q4_hc_fp16x2())) {
        if (n_tok <= 32) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_coop(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 32) {
                const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_coop(a + t0, nt, xn_scratch + (size_t) t0 * HC * N, stream,
                                              (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
        if (n_tok <= 16) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_wmma(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_wmma(a + t0, nt, xn_scratch + (size_t) t0 * HC * N, stream,
                                              (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
    }
    if (n_tok >= 1 && n_tok <= kFusedGrWideT && a != nullptr && (strata::core::r9700_q4_hc_r97() || strata::core::kqp_amd_dec())) {
        if (n_tok <= 32) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_coop_exact(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else if (strata::core::kqp_r9700_active()) {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 32) {
                const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_coop_exact(a + t0, nt, stream, (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
        if (n_tok <= 16) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_exact(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool q8_r97 = false;
            if (strata::core::kqp_amd_active() && fused_gr_q8_r97_exact_wide(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;   // the wide launch is the KQP AMD switch's; off: the 16-token slices of 0.2.33
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_exact(a + t0, nt, stream, (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
    }
#endif
#if defined(__HIPCC__)
    if (n_tok >= strata::core::r9700_q4_hc_wide_min_t() && n_tok <= kFusedGrWideT &&
        a != nullptr && xn_scratch != nullptr && strata::core::r9700_q4_hc_wide()) {
        bool q8_r97 = false;
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
    }
#endif
    if (n_tok <= kFusedGrMaxT) return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
#if !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    // CUDA EXACT mode (STRATA_KQP_PARALLEL=1 exact or STRATA_KQP_CUDA=1 exact):
    // Use fused_gr_q8_wide_exact_cuda (0.000000 ULP vs T<=8 gr_down_q8_fast_kernel + gr_up_q8_tc_kernel,
    // loading q8_up once for all T=9..128 tokens) and fall back to exact 8-token slices if unsupported.
    const bool cuda_kqp_exact = strata::core::kqp_parallel_exact()
#if STRATA_FUSED_GR_HAS_KQP_CUDA
                                || strata::core::kqp_cuda_active()
#endif
        ;
    if (cuda_kqp_exact) {
        bool q8_ex = false;
        if (fused_gr_q8_wide_exact_cuda(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_ex)) return q8_ex;
    }
#else
    const bool cuda_kqp_exact = false;
#endif
    bool q8 = false;
    if (!cuda_kqp_exact && n_tok <= 64) {
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8)) return q8;
    } else if (!cuda_kqp_exact) {
        // Chunk >64 tokens safely: if c0=0 runs fused_gr_q8_wide(64) (which may apply residual in-place),
        // handle any remaining chunk (including a <= kFusedGrMaxT tail) without ever re-running c0=0.
        bool q8_0 = false;
        if (fused_gr_q8_wide(a, 64, xn_scratch, stream, stamp_buf, stamp_i0, &q8_0)) {
            bool all_q8 = q8_0;
            unsigned long long* const d_tmp = (stamp_buf != nullptr) ? gr_stamp_tmp_ptr((cudaStream_t) stream) : nullptr;
            for (int c0 = 64; c0 < n_tok; c0 += 64) {
                const int ct = n_tok - c0 < 64 ? n_tok - c0 : 64;
                bool q8_s = false;
                if (ct > kFusedGrMaxT && fused_gr_q8_wide(a + c0, ct, xn_scratch + (size_t) c0 * D, stream, d_tmp, 0, &q8_s)) {
                    if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                    all_q8 = all_q8 && q8_s;
                } else {
                    for (int k0 = 0; k0 < ct; k0 += kFusedGrMaxT) {
                        const int kt = ct - k0 < kFusedGrMaxT ? ct - k0 : kFusedGrMaxT;
                        FusedGrArgs s[kFusedGrMaxT];
                        for (int k = 0; k < kt; ++k) s[k] = a[c0 + k0 + k];
                        s[0].q8_cnt = a[0].q8_cnt;
                        all_q8 = fused_gr_read_multi_slice(s, kt, xn_scratch + (size_t) (c0 + k0) * D, stream, d_tmp, 0) && all_q8;
                        if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                    }
                }
            }
            return all_q8;
        }
    }
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    {
        const int max_bf16tc_t = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
        if (n_tok > kFusedGrMaxT && hc_bf16tc_native_on() && bf16tc_wide_args_ok(a, n_tok, xn_scratch)) {
            if (n_tok <= max_bf16tc_t) {
                if (launch_bf16tc_wide(a, n_tok, xn_scratch, (cudaStream_t) stream, stamp_buf, stamp_i0))
                    return a[0].q8_mixed != nullptr;
            } else {
                // Chunk n_tok > max_bf16tc_t (e.g., T=48 -> 32+16, T=64 -> 32+32) into wide slices of <= max_bf16tc_t
                // instead of falling through to 8-token slices (saves ~1,700 graph nodes at T=64, 0-ULP bit-exact).
                if (launch_bf16tc_wide(a, max_bf16tc_t, xn_scratch, (cudaStream_t) stream, stamp_buf, stamp_i0)) {
                    bool all_q8 = (a[0].q8_mixed != nullptr);
                    unsigned long long* const d_tmp = (stamp_buf != nullptr)
                        ? gr_stamp_tmp_ptr((cudaStream_t) stream)
                        : nullptr;
                    for (int c0 = max_bf16tc_t; c0 < n_tok; c0 += max_bf16tc_t) {
                        const int ct = (n_tok - c0 < max_bf16tc_t) ? (n_tok - c0) : max_bf16tc_t;
                        bool handled = false;
                        if (ct > kFusedGrMaxT) {
                            FusedGrArgs ws[32];
                            for (int k = 0; k < ct; ++k) {
                                ws[k] = a[c0 + k];
                                ws[k].q8_cnt = a[0].q8_cnt;
                            }
                            if (launch_bf16tc_wide(ws, ct, xn_scratch + (size_t) c0 * D, (cudaStream_t) stream,
                                                   d_tmp, 0)) {
                                if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                                all_q8 = all_q8 && (a[0].q8_mixed != nullptr);
                                handled = true;
                            }
                        }
                        if (!handled) {
                            for (int k0 = 0; k0 < ct; k0 += kFusedGrMaxT) {
                                const int kt = (ct - k0 < kFusedGrMaxT) ? (ct - k0) : kFusedGrMaxT;
                                FusedGrArgs s[kFusedGrMaxT];
                                for (int k = 0; k < kt; ++k) s[k] = a[c0 + k0 + k];
                                s[0].q8_cnt = a[0].q8_cnt;
                                all_q8 = fused_gr_read_multi_slice(s, kt, xn_scratch + (size_t) (c0 + k0) * D,
                                                                   stream, d_tmp, 0) && all_q8;
                                if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                            }
                        }
                    }
                    return all_q8;
                }
            }
        }
    }
#endif
    unsigned long long* const d_tmp = (stamp_buf != nullptr && n_tok > kFusedGrMaxT)
        ? gr_stamp_tmp_ptr((cudaStream_t) stream)
        : nullptr;
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
        // Preserve the two ordered eight-row slices, sharing the up weights.
        // The verifier passes the same counter to each row. Other callers
        // with a token-zero-only counter stay on the slice fallback.
        if (schedule.pair(n_tok,stamp_buf!=nullptr) && n_tok-c0>=16 &&
            c0%16==0 && a[c0].q8_cnt==a[0].q8_cnt &&
            gr_pair16(a+c0,xn_scratch+(size_t)c0*D,(cudaStream_t)stream)) {
            c0 += 16-kFusedGrMaxT;
            q8 = true;
            continue;
        }
#endif
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        if (c0 == 0) {
            q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, stamp_buf, stamp_i0);
        } else {
            q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, d_tmp, 0);
            if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
        }
    }
    return q8;
}

bool fused_gr_bf16tc_wide_active() noexcept {
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    return hc_bf16tc_native_on();
#else
    return false;
#endif
}

bool fused_gr_bf16tc_sm120_active() noexcept {
#if !defined(__HIPCC__)
    return hc_bf16tc_sm120_on();
#else
    return false;
#endif
}

int fused_gr_bf16tc_wide_cap() noexcept {
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    if (!hc_bf16tc_native_on()) return 0;
    const int cap = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
    return cap < STRATA_VERIFY_MAX_T ? cap : STRATA_VERIFY_MAX_T;
#else
    return 0;
#endif
}

void fused_gr_bf16tc_prewarm(void* stream) {
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (!hc_bf16tc_native_on()) return;
    cudaStream_t st = (cudaStream_t) stream;
    (void) hc_bf16tc_fuse_done_ptr(st);
#if defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 32
    if (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on()) {
        (void) ensure_bf16tc_wide_down_smem<4>(dev, false);
        (void) ensure_bf16tc_wide_down_smem<4>(dev, true);
        (void) ensure_bf16tc_wide_fuse_red_smem<4>(dev, false);
        (void) ensure_bf16tc_wide_fuse_red_smem<4>(dev, true);
    }
#endif
#else
    (void) stream;
#endif
}

bool fused_gr_bf16tc_sm120_selftest(bool verbose) {
#if defined(__HIPCC__)
    (void) verbose;
    return true;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) {
        (void) verbose;
        return true;
    } else {
    if (!hc_bf16tc_native_on()) return true;
    struct ScopedSm120Override {
        int prev = -1;
        ScopedSm120Override() : prev(g_bf16tc_sm120_override) {}
        ~ScopedSm120Override() { g_bf16tc_sm120_override = prev; }
    } ov_guard;

    g_bf16tc_sm120_override = 1;
    fused_gr_bf16tc_prewarm(nullptr);
    constexpr int MAX_T = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
    constexpr size_t kQRowB = (size_t) (N / 32) * sizeof(GrQ81);
    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_r0((size_t) MAX_T * D), h_r1((size_t) MAX_T * D), h_r2((size_t) MAX_T * D);
    std::vector<float> h_bo((size_t) MAX_T * N), h_ip((size_t) MAX_T * HC), h_inj_sent((size_t) MAX_T * HC, -73.25f);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (size_t i = 0; i < h_r0.size(); ++i) {
        h_r0[i] = nd(rng);
        h_r1[i] = -0.7f * h_r0[i] + 0.11f;
        h_r2[i] = 0.45f * h_r0[i] - 0.19f;
    }
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 1.5f * nd(rng);

    uint16_t *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    float *d_norm = nullptr, *d_r = nullptr, *d_bo = nullptr, *d_ip = nullptr, *d_xn = nullptr;
    float *d_lo = nullptr, *d_rs = nullptr, *d_inj_out = nullptr, *d_mix = nullptr;
    uint8_t* d_q = nullptr;
    unsigned* d_cnt = nullptr;
    cudaStream_t st = nullptr;
    auto cleanup = [&] {
        if (st) { cudaStreamSynchronize(st); cudaStreamDestroy(st); }
        cudaFree(d_down); cudaFree(d_up); cudaFree(d_inj); cudaFree(d_norm);
        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_ip); cudaFree(d_xn);
        cudaFree(d_lo); cudaFree(d_rs); cudaFree(d_inj_out); cudaFree(d_mix);
        cudaFree(d_q); cudaFree(d_cnt);
        (void) cudaGetLastError();
    };
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&d_down, h_down.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_up, h_up.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_inj, h_inj.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_norm, h_norm.size() * 4) != cudaSuccess ||
        cudaMalloc(&d_r, (size_t) MAX_T * D * 4) != cudaSuccess ||
        cudaMalloc(&d_bo, (size_t) MAX_T * N * 4) != cudaSuccess ||
        cudaMalloc(&d_ip, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_xn, (size_t) MAX_T * D * 4) != cudaSuccess ||
        cudaMalloc(&d_lo, (size_t) MAX_T * LR * 4) != cudaSuccess ||
        cudaMalloc(&d_rs, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_inj_out, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_mix, (size_t) MAX_T * N * 4) != cudaSuccess ||
        cudaMalloc(&d_q, (size_t) MAX_T * kQRowB) != cudaSuccess ||
        cudaMalloc(&d_cnt, (size_t) (N / 32) * sizeof(unsigned)) != cudaSuccess ||
        cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
    }

    struct Snap {
        std::vector<float> r_out, rs, lo, inj, mix;
        std::vector<uint8_t> q8;
        bool wrote_q8 = false;
    };
    auto make_args = [&](int tt, bool apply, bool has_inj, bool want_q8) {
        std::vector<FusedGrArgs> fa((size_t) tt);
        for (int k = 0; k < tt; ++k) {
            fa[(size_t) k].R = d_r + (size_t) k * D;
            fa[(size_t) k].R_out = d_r + (size_t) k * D;
            fa[(size_t) k].apply = apply;
            fa[(size_t) k].bo_prev = d_bo + (size_t) k * N;
            fa[(size_t) k].inj_prev = d_ip + (size_t) k * HC;
            fa[(size_t) k].w_norm = d_norm;
            fa[(size_t) k].w_down = d_down;
            fa[(size_t) k].w_up = d_up;
            fa[(size_t) k].w_inject = has_inj ? d_inj : nullptr;
            fa[(size_t) k].eps = 1e-6f;
            fa[(size_t) k].lo = d_lo + (size_t) k * LR;
            fa[(size_t) k].rs = d_rs + (size_t) k * HC;
            fa[(size_t) k].inject_out = has_inj ? (d_inj_out + (size_t) k * HC) : nullptr;
            fa[(size_t) k].mixed = d_mix + (size_t) k * N;
            fa[(size_t) k].q8_mixed = want_q8 ? (d_q + (size_t) k * kQRowB) : nullptr;
            fa[(size_t) k].q8_cnt = d_cnt;
        }
        return fa;
    };
    auto read_snap = [&](int tt, bool wrote_q8) {
        Snap s;
        s.wrote_q8 = wrote_q8;
        s.r_out.resize((size_t) tt * D);
        s.rs.resize((size_t) tt * HC);
        s.lo.resize((size_t) tt * LR);
        s.inj.resize((size_t) tt * HC);
        s.mix.resize((size_t) tt * N);
        s.q8.resize((size_t) tt * kQRowB);
        cudaMemcpy(s.r_out.data(), d_r, s.r_out.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.rs.data(), d_rs, s.rs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.lo.data(), d_lo, s.lo.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.inj.data(), d_inj_out, s.inj.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.mix.data(), d_mix, s.mix.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.q8.data(), d_q, s.q8.size(), cudaMemcpyDeviceToHost);
        return s;
    };
    auto run_mode = [&](int mode, int tt, const std::vector<float>& hr, bool apply, bool has_inj, bool want_q8, int poison) {
        g_bf16tc_sm120_override = mode;
        auto fa = make_args(tt, apply, has_inj, want_q8);
        cudaMemcpyAsync(d_r, hr.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(d_xn, poison, (size_t) tt * D * 4, st);
        cudaMemsetAsync(d_lo, poison, (size_t) tt * LR * 4, st);
        cudaMemsetAsync(d_rs, poison, (size_t) tt * HC * 4, st);
        if (!has_inj) {
            cudaMemcpyAsync(d_inj_out, h_inj_sent.data(), (size_t) tt * HC * 4, cudaMemcpyHostToDevice, st);
        } else {
            cudaMemsetAsync(d_inj_out, poison, (size_t) tt * HC * 4, st);
        }
        cudaMemsetAsync(d_mix, poison, (size_t) tt * N * 4, st);
        cudaMemsetAsync(d_q, poison, (size_t) tt * kQRowB, st);
        cudaMemsetAsync(d_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), st);
        const bool wq = fused_gr_read_multi(fa.data(), tt, d_xn, st);
        cudaStreamSynchronize(st);
        return read_snap(tt, wq);
    };
    auto cmp_exact = [](const Snap& ref, const Snap& got, bool has_inj, bool want_q8, size_t* bit_diffs) {
        auto count_f = [](const std::vector<float>& a, const std::vector<float>& b) -> size_t {
            size_t d = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                uint32_t u1, u2;
                std::memcpy(&u1, &a[i], 4);
                std::memcpy(&u2, &b[i], 4);
                if (u1 != u2 || !std::isfinite(b[i])) ++d;
            }
            return d;
        };
        size_t d = count_f(ref.r_out, got.r_out) + count_f(ref.rs, got.rs) +
                   count_f(ref.lo, got.lo) + count_f(ref.mix, got.mix);
        if (has_inj) d += count_f(ref.inj, got.inj);
        if (want_q8 && std::memcmp(ref.q8.data(), got.q8.data(), ref.q8.size()) != 0) ++d;
        if (ref.wrote_q8 != got.wrote_q8) ++d;
        if (bit_diffs) *bit_diffs = d;
        return d == 0;
    };

    bool all_ok = true;
    const int test_ts[] = {1, 2, 4, 7, 8, 9, 12, 16, 24, 25, 32, 48, 64};
    for (int tt : test_ts) {
        if (tt > MAX_T) continue;
        const Snap ref = run_mode(0, tt, h_r0, true, true, true, 0x5a);
        for (int mode : {1, 2}) {
            const Snap got = run_mode(mode, tt, h_r0, true, true, true, 0xa5);
            size_t diffs = 0;
            const bool ok = ref.wrote_q8 && cmp_exact(ref, got, true, true, &diffs);
            if (!ok) all_ok = false;
            if (verbose) {
                std::fprintf(stderr, "strata hc: BF16TC_SM120=%d 0-ULP T=%2d: %s (bit_diff=%zu)\n",
                             mode, tt, ok ? "PASS" : "FAIL", diffs);
            }
        }
    }
    // Edge cases: apply=false, w_inject=nullptr, q8_mixed=nullptr at T=8 and max T across modes 1, 2.
    const int edge_ts[2] = {8, MAX_T};
    for (int ei = 0; ei < 2; ++ei) {
        const int et = edge_ts[ei];
        if (ei == 1 && et <= 8) continue;
        for (int ec = 0; ec < 3; ++ec) {
            const bool apply = (ec != 0);
            const bool has_inj = (ec != 1);
            const bool want_q8 = (ec != 2);
            const Snap ref = run_mode(0, et, h_r0, apply, has_inj, want_q8, 0x5a);
            for (int mode : {1, 2}) {
                const Snap got = run_mode(mode, et, h_r0, apply, has_inj, want_q8, 0xa5);
                size_t diffs = 0;
                bool ok = (got.wrote_q8 == want_q8) && cmp_exact(ref, got, has_inj, want_q8, &diffs);
                if (!apply && std::memcmp(got.r_out.data(), h_r0.data(), got.r_out.size() * 4) != 0) ok = false;
                if (!has_inj) {
                    for (float v : got.inj) if (v != -73.25f) { ok = false; break; }
                }
                if (!ok) all_ok = false;
                if (verbose) {
                    std::fprintf(stderr, "strata hc: BF16TC_SM120=%d edge T=%2d(apply=%d inj=%d q8=%d): %s (bit_diff=%zu)\n",
                                 mode, et, (int) apply, (int) has_inj, (int) want_q8, ok ? "PASS" : "FAIL", diffs);
                }
            }
        }
    }
    // CUDA Graph capture + 3x replay with PDL scope enabled and mutated inputs across modes 1, 2.
    {
        const bool prev_pdl = pdl_scope();
        pdl_scope() = true;
        const std::vector<float>* inputs[3] = {&h_r0, &h_r1, &h_r2};
        const int g_ts[] = {8, 16, 32, 64};
        for (int mode : {1, 2}) {
            for (int gt : g_ts) {
                if (gt > MAX_T) continue;
                g_bf16tc_sm120_override = mode;
                auto ga = make_args(gt, true, true, true);
                cudaGraph_t gg = nullptr;
                cudaGraphExec_t gx = nullptr;
                bool g_ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                bool gw = false;
                if (g_ok) {
                    gw = fused_gr_read_multi(ga.data(), gt, d_xn, st);
                    g_ok = gw && cudaStreamEndCapture(st, &gg) == cudaSuccess &&
                           cudaGraphInstantiate(&gx, gg, nullptr, nullptr, 0) == cudaSuccess;
                }
                Snap prev_g;
                for (int rep = 0; rep < 3 && g_ok; ++rep) {
                    const auto& in_r = *inputs[rep];
                    cudaMemcpyAsync(d_r, in_r.data(), (size_t) gt * D * 4, cudaMemcpyHostToDevice, st);
                    cudaMemsetAsync(d_xn, 0x5a + rep, (size_t) gt * D * 4, st);
                    cudaMemsetAsync(d_lo, 0x5a + rep, (size_t) gt * LR * 4, st);
                    cudaMemsetAsync(d_rs, 0x5a + rep, (size_t) gt * HC * 4, st);
                    cudaMemsetAsync(d_inj_out, 0x5a + rep, (size_t) gt * HC * 4, st);
                    cudaMemsetAsync(d_mix, 0x5a + rep, (size_t) gt * N * 4, st);
                    cudaMemsetAsync(d_q, 0x5a + rep, (size_t) gt * kQRowB, st);
                    cudaMemsetAsync(d_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), st);
                    g_ok = cudaGraphLaunch(gx, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
                    const Snap got = read_snap(gt, gw);
                    const Snap ref = run_mode(0, gt, in_r, true, true, true, 0xa5);
                    size_t diffs = 0;
                    g_ok = g_ok && cmp_exact(ref, got, true, true, &diffs);
                    if (rep > 0 && std::memcmp(prev_g.mix.data(), got.mix.data(), got.mix.size() * 4) == 0) g_ok = false;
                    prev_g = got;
                }
                if (gx) cudaGraphExecDestroy(gx);
                if (gg) cudaGraphDestroy(gg);
                if (!g_ok) all_ok = false;
                if (verbose) {
                    std::fprintf(stderr, "strata hc: BF16TC_SM120=%d graph+PDL 3x replay 0-ULP T=%2d: %s\n",
                                 mode, gt, g_ok ? "PASS" : "FAIL");
                }
            }
        }
        pdl_scope() = prev_pdl;
    }

    cleanup();
    return all_ok;
    }
#endif
}

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))
__global__ void __launch_bounds__(256) gr_quantize_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) w[b * 32 + lane] << 16);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* o = out + b * 34;
    if (lane == 0) {
        // Avoid nvcc/ptxas lowering __half_as_ushort(__float2half_rn(d)) + u8 byte store to F2I.U8.F16.TRUNC (see f16_bits.hpp).
        const uint16_t h = strata::kernels::f16_from_f32(d);
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
    }
    o[2 + lane] = (uint8_t) (int8_t) lrintf(roundf(v * id));
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = q8 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[b * 32 + lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
}

static bool hc_soa128_sm75_enabled() {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_SOA128_SM75");
        return (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    if (!env) return false;
    if (kFusedGrWideT > kFusedGrMaxT && hc_wide_enabled()) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int ma = 0, mi = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                          ma == 7 && mi >= 5;
        if (!good) (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
#else
    return false;
#endif
}

bool fused_gr_hc_soa128_enabled() {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (hc_soa128_sm75_enabled()) return true;
    const char* v = std::getenv("STRATA_HC_SOA128");
    if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
    // Wide down quantizes normalized activations to Q8_1; SoA slices use FP32.
    // Keep AoS at load time whenever a later window can take the wide path.
    if (kFusedGrWideT > kFusedGrMaxT && hc_wide_enabled()) return false;
    // Require tc_mode == 1 so STRATA_HC_Q8_TC=0|2 never repacks in-place and then falls through to AoS kernels.
    return hc_q8_tc_mode() == 1 && hc_soa128_device_ok();
#else
    return false;
#endif
}

