// iq: native_expert_grouped dispatch and the layout macros

#pragma once


void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
#if STRATA_EXP_LAYOUTS && defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    bool s8_converted = false;   // #10584: STRATA_HIP_EXP_STRIDED8 runs strided decode calls as full calls (keeping default down)
    if (grid_groups > 0 && grid_groups < cap_groups && g_exp_mode < 0 && hip_exp_strided8_on()) {
        grid_groups = 0;
        s8_converted = true;
    }
#else
    constexpr bool s8_converted = false;
#endif
    strata::dispatch::kernel(strata::dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);   // BW-MEASURE: one grouped expert call
    if (L.n_ff % 32 != 0) { std::fprintf(stderr, "native_expert_grouped: n_ff %lld\n", (long long) L.n_ff); std::exit(1); }
    // Blackwell sm_120/sm_121 Tensor Core NVFP4 grouped verify (T >= 2, cap_entries > 10):
    // single-token T=1 (cap_entries <= 10) stays on sub-warp row_dot_20_sub8 to avoid m16n8k16 N=8 padding.
    if (!g_grouped_v1 && cap_entries > 10 && L.gu_type == 40 && L.d_type == 40 && !L.gu_nib && L.had_block == 0 && g_exp_phase == 0 &&
        nvfp4_decode_sm120_available()) {
        const size_t f0 = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
        const size_t fa0 = (f0 + 255) & ~(size_t) 255;
        void* hq_ptr = (uint8_t*) scratch + 3 * fa0;
        if (nvfp4_decode_sm120_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                       cap_groups, cap_entries, x_q8_1, hq_ptr, out, stream)) {
            return;
        }
    }
#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    // Spec K7-2 + KQP multiplicity-bucketed MoE scheduler (T=8..64, all 7 GSQ-RCO/K-quant formats).
    bool w64_tc_gu_done = false;
    bool w64_tc_hot_gu = false;
    bool w64_tc_hot_dn = false;
    bool w64_kqp_bucketed = false;
    const int32_t* w64_cold_cnt = nullptr;
    const int32_t* w64_cold_idx = nullptr;
    if (!g_grouped_v1 && !nib_layout(L) && g_exp_mode < 0 && g_exp_phase == 0 &&
        (grid_groups == 0 || grid_groups >= cap_groups)) {
        const bool hot_cold_ok = (exp_mode() == 8 && L.n_embd == 2048 && (gu_nt512() || strata::nv8211_current() || strata::core::kqp_parallel_active() || std::getenv("STRATA_MOE_W64_TC") != nullptr));
        const int w64_rc = launch_moe_w64_tc_kq(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                                                (const block_q8_1*) x_q8_1, scratch, out, hot_cold_ok, (cudaStream_t) stream,
                                                &w64_cold_cnt, &w64_cold_idx, &w64_kqp_bucketed);
        if (w64_rc == 1) {
            strata::dispatch::kernel(strata::dispatch::kExpert, 3, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            check("native_expert_grouped/w64_tc_kq");
            return;
        }
        w64_tc_gu_done = (w64_rc == 2);
        w64_tc_hot_gu = (w64_rc == 3 || w64_rc == 4);
        w64_tc_hot_dn = (w64_rc == 3);
    }
#else
    const bool w64_tc_gu_done = false;
    const bool w64_tc_hot_gu = false; (void) w64_tc_hot_gu;
    const bool w64_tc_hot_dn = false; (void) w64_tc_hot_dn;
    const bool w64_kqp_bucketed = false; (void) w64_kqp_bucketed;
    const int32_t* w64_cold_cnt = nullptr; (void) w64_cold_cnt;
    const int32_t* w64_cold_idx = nullptr; (void) w64_cold_idx;
#endif
    // (OWN-I8: this fallback no longer hands its calls to native_expert_i8: that kernel reads its own activation image, native_expert_i8_quantize's, and this call's rows are q8_1
    //  blocks.  The prompt path's MMQ groups, where the kernel was measured, quantize the image themselves.)
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
#if !STRATA_EXPERT_NIBBLE_BUILT
    if (L.gu_nib) {   // STRATA_EXPERT_NIBBLE's slots: the switch is refused at start in a build without the kernels
        std::fprintf(stderr, "native_expert_grouped: 4-bit gate/up slots are not built into this engine\n");
        std::exit(1);
    }
#endif
    // STRATA_EXPERT_NIBBLE (nib_layout): only the gate/up step below takes another kernel (launch_gu_nib, in place of
    // launch_gu); SwiGLU, the q8_1 quantization and the down rows (GGUF, at L.down_off) are the layout's own
    static const bool v2 = [] { const char* v = std::getenv("STRATA_EXPERT_V2"); return v && v[0] == '1'; }();
    if (v2 && !nib_layout(L) && L.had_block == 0 && L.tail_off == 0 && L.gu_type == 21 && L.d_type == 20 && L.n_embd == 2560 && L.n_ff == 640) {   // S26: see s26_gu_l_kernel
        // S26 STRATA_TSUM=1: the sums as one transposed butterfly per warp (s26_tsum.cuh; bitwise the same values)
        static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
        // (+ down rows' items spread evenly over the lanes, one load group: bitwise, harness 1.09-1.12x vs 1.03-1.06x;
        // the same for gate / up was 0.6-0.8x)
        if (ts) s26_launch_l<true, true, 4, 4, true, true, true, 1>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                             hq, out, (long long) cap_entries * L.n_ff);
        else s26_launch_l<true, true, 4, 4, true, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                        hq, out, (long long) cap_entries * L.n_ff);
        check("native_expert_grouped (v2)");
        return;
    }
    // stream B: UD-Q4_K_XL's Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down (see S27 above)
    // MODEL-UPDATE: on by default on gfx12 (every output the old kernels' bits; R9700, UD-Q4_K_XL decode, 5 interleaved
    // pairs: story +1.2% 5/5, code +0.8% 5/5, after 6K +0.2% 4/5) and, since round 0215, on Windows gfx1151 (below);
    // STRATA_EXPERT_V2K=0 turns it off, =1 turns it on elsewhere (not measured on other cards)
    static const bool v2k = [] {
        const char* v = std::getenv("STRATA_EXPERT_V2K");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        int dev = 0;
        cudaDeviceProp p;
        const bool ok = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        const bool g12 = ok && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
#if defined(_WIN32)
        // round 0215 (Strix Halo, Windows gfx1151, UD-Q4_K_XL, DFlash2 serve, 16 request pairs): window time -4.0 % (16 of 16 pairs faster,
        // mean x1.040, range x1.020-1.056, the same window and token count in every pair); STRATA_EXPERT_V2K=0 turns it off
        const bool strix = ok && strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName);
#else
        const bool strix = false;
#endif
        (void) cudaGetLastError();
        return g12 || strix;
#else
        return false;
#endif
    }();
    // Qwen3.6-35B-A3B / Qwen4-35B-A3B (n_embd 2048, n_ff 512, Q4_K / Q5_K gate+up, Q5_K down): under STRATA_HALO_Q4=1 fast mode,
    // prefer 2-kernel fused EXP_MODE=8 + sub16 down over 3-kernel v2k unless STRATA_EXPERT_V2K=1 was set explicitly.
    const bool halo_skip_v2k = (strata::core::halo_q4_fast() || strata::core::r9700_q4_active()) && std::getenv("STRATA_EXPERT_V2K") == nullptr;
    const bool q36geo = L.n_embd == 2048 && L.n_ff == 512 && L.d_type == 13 && !halo_skip_v2k;
    if (v2k && L.had_block == 0 && L.tail_off == 0 && (L.gu_type == 12 || L.gu_type == 13) &&
        (((L.d_type == 7 || L.d_type == 8) && L.n_embd == 2560 && L.n_ff == 640) || q36geo)) {
        static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
        const long long nh = (long long) cap_entries * L.n_ff;
#define STRATA_V2K(G, D) s27_launch_ts<G, D>(ts, L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh)
        if (q36geo) {
            // the gate/up of the V2K path (4 rows per warp, the chunk's activations in LDS) + SwiGLU/q8_1, and the old down kernel:
            // for n_ff 512 the new down kernel measured slower (15.1 vs 13.4 us per layer on gfx1201, R9700)
            const dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * 4)), (unsigned) cap_groups);
            if (L.gu_type == 12) s27_gu_kernel<12, true, 4, false><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else s27_gu_kernel<13, true, 4, false><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            s26_swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, nh);
            const dim3 gd((unsigned) ((L.n_embd + 7) / 8), (unsigned) cap_groups);
            launch_down<13>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
        else if (L.gu_type == 12 && L.d_type == 7) STRATA_V2K(12, 7);
        else if (L.gu_type == 12) STRATA_V2K(12, 8);
        else if (L.d_type == 7) STRATA_V2K(13, 7);
        else STRATA_V2K(13, 8);
#undef STRATA_V2K
        check("native_expert_grouped (v2k)");
        return;
    }
    const bool v1 = g_grouped_v1;
    const int64_t gy = (v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    // gu_sub16_rows: launch_gu takes the 16-row (16-lane) kernel only for a split format whose rows have exactly 80 calls
    // (native_gu_multi_kernel: xb == 80 && nb * ipb == 80); every other row shape runs its full-warp rows, 8 a block, in
    // ONE pass over blockIdx.x, so a 16-row grid there computed only rows 0 .. n_ff - 1 (the gate) and never the up rows.
    // That was the case of Q8_0 gate/up (320 calls at 2560; UD-Q6_K_XL layer 2, the rt-q8 drafter) with STRATA_KQ_SPLIT=1;
    // the old test (qk != 128, not Q4_K / Q5_K) gives the same 16 / 8 as this one for every other split type (IQ*, Q2_0,
    // NVFP4: 80 calls; Q4_K / Q5_K / APR trellis: 160).
    const bool gu_sub16_rows = !g_old_kernels && !g_no_sub16_gu && gu_split(L.gu_type) &&
                               ((L.n_embd == 2560 && gu_calls(L.gu_type, L.n_embd) == 80) || iq_sub64_gu(L));
    const int gu_rows = gu_sub16_rows ? 16 : GU_ROWS;
    const dim3 ggu((unsigned) ((2 * L.n_ff + gu_rows - 1) / gu_rows), (unsigned) gy);
#if STRATA_EXP_LAYOUTS
#if defined(STRATA_HIP_GFX906)
    const int em0 = exp_mode();
#else
    // CUDA: the AMD layouts launch a block row per possible group, so a call that strides (a verify window's PCIe
    // call, grid_groups 1..cap) keeps the CUDA layout: V100, 0 groups 11.3 vs 6.5 us, 1 group of 2 29.6 vs 21.3
    const int em0 = (grid_groups > 0 && grid_groups < cap_groups) ? 0 : exp_mode();
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    // Opt-in IQ3_S / IQ3_XXS / IQ2_S / IQ4_XS NT=512 GU + sub8_512 Down for routed-only (non-sh9) layers (STRATA_IQ3_SH9=1).
    if (!v1 && !nib_layout(L) && L.had_block == 0 && L.tail_off == 0 && em0 == 8 && g_exp_phase == 0 &&
        L.n_embd == 2048 && L.n_ff == 512 && iq3_sh9_env() && iq3_sh9_nt512_ok(true) && sh9_dev_cc_ok() &&
        moe_sh9_iq_type_ok(L.gu_type) && (moe_sh9_iq_type_ok(L.d_type) || moe_sh9_type_ok(L.d_type))) {
        const dim3 gl_gu((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
        const size_t sh_gu = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 18: launch_pdl(native_gu_fused_iq_sh9_kernel<18, false>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const uint8_t*) nullptr, (const uint8_t*) nullptr, (block_q8_1*) nullptr, 0); break;
            case 21: launch_pdl(native_gu_fused_iq_sh9_kernel<21, false>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const uint8_t*) nullptr, (const uint8_t*) nullptr, (block_q8_1*) nullptr, 0); break;
            case 22: launch_pdl(native_gu_fused_iq_sh9_kernel<22, false>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const uint8_t*) nullptr, (const uint8_t*) nullptr, (block_q8_1*) nullptr, 0); break;
            case 23: launch_pdl(native_gu_fused_iq_sh9_kernel<23, false>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const uint8_t*) nullptr, (const uint8_t*) nullptr, (block_q8_1*) nullptr, 0); break;
            default: break;
        }
        const dim3 gl_dn((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const size_t sh_dn = (size_t) LDS_NT * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
        if (moe_sh9_iq_type_ok(L.d_type)) {
            if (cap_groups > 8) {
                switch (L.d_type) {
                    case 18: launch_pdl(native_down_lds_iq_sh9_kernel<18, false>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                    case 21: launch_pdl(native_down_lds_iq_sh9_kernel<21, false>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                    case 22: launch_pdl(native_down_lds_iq_sh9_kernel<22, false>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                    case 23: launch_pdl(native_down_lds_iq_sh9_kernel<23, false>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                    default: break;
                }
            } else {
                switch (L.d_type) {
                    case 18: launch_pdl(native_down_lds_kernel<18>, gl_dn, dim3(256), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
                    case 21: launch_pdl(native_down_lds_kernel<21>, gl_dn, dim3(256), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
                    case 22: launch_pdl(native_down_lds_kernel<22>, gl_dn, dim3(256), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
                    case 23: launch_pdl(native_down_lds_kernel<23>, gl_dn, dim3(256), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
                    default: break;
                }
            }
        } else {
            switch (L.d_type) {
                case 8:  launch_pdl(native_down_lds_kernel<8, 512>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
                case 12: launch_pdl(native_down_lds_kernel<12, 512>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
                case 13: launch_pdl(native_down_lds_kernel<13, 512>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
#ifdef STRATA_Q6K_EXPERTS
                case 14: launch_pdl(native_down_lds_kernel<14, 512>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); break;
#endif
                default: break;
            }
        }
        strata::dispatch::kernel(strata::dispatch::kExpert, 1, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
        check("native_expert_grouped/iq_nt512");
        return;
    }
#endif
#endif
#endif
#if STRATA_EXP_LAYOUTS
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    // Opt-in wide-window (T >= 9) INT8 Tensor Core grouped NVFP4 decode MoE (STRATA_NVFP4_DEC_WIDE_TC=1).
    if (!v1 && !g_old_kernels && !g_no_sub16_gu && !w64_tc_gu_done && g_exp_phase == 0 &&
        (em0 == 8 || em0 == 0) &&
        iq_nvfp4_wide_tc_try(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                             cap_groups, cap_entries, gy, X, hq, out, s)) {
        strata::dispatch::kernel(strata::dispatch::kExpert, 2, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
        check("native_expert_grouped/nvfp4_wide_tc");
        return;
    }
#endif
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    // Opt-in 0-ULP persistent single-launch GU->SwiGLU->Q8_1->Down for NVFP4 decode (STRATA_IQ_NVFP4_FUSED_GUD=1).
    if (!v1 && !g_old_kernels && !g_no_sub16_gu && !w64_tc_gu_done && g_exp_phase == 0 &&
        (grid_groups <= 0 || grid_groups >= cap_groups) && (em0 == 8 || em0 == 0) &&
        iq_nvfp4_fused_gud_try(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, hq, out, s)) {
        strata::dispatch::kernel(strata::dispatch::kExpert, 1, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
        check("native_expert_grouped/nvfp4_fused_gud");
        return;
    }
#endif
    const bool fused_gu = w64_tc_gu_done || (!nib_layout(L) && L.had_block == 0 && em0 == 8 && L.n_embd <= 4096 &&
                          ((kExpLds16 && L.gu_type == 16) || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 19 || L.gu_type == 20 ||
                           L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42 ||
                           L.gu_type == 8 || L.gu_type == 10 || L.gu_type == 11 || L.gu_type == 12 || L.gu_type == 13 ||
#ifdef STRATA_Q6K_EXPERTS
                           L.gu_type == 14 ||
#endif
                           L.gu_type == 40) &&
                          L.n_ff % 32 == 0);
    if (fused_gu && g_exp_phase != 2 && !w64_tc_gu_done) {
        const dim3 gl((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
#define STRATA_GU_FUSED_PDL(T) launch_pdl(native_gu_fused_kernel<T>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr)
#define STRATA_GU_FUSED_PDL_512(T) launch_pdl(native_gu_fused_kernel<T, 512>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr)
        const bool nt512 = gu_nt512() && L.n_embd == 2048 && (L.gu_type == 8 || (L.gu_type >= 10 && L.gu_type <= 13)
#ifdef STRATA_Q6K_EXPERTS
                                                                || L.gu_type == 14
#endif
                                                                );   // K-quant / Q8_0 gate-up of Qwen4's width: 16 warps a block (STRATA_GU_NT512=1)
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
        if (w64_tc_hot_gu) {
            const int cold_y_cap = w64_kqp_bucketed ? 128 : 96;
            const dim3 gl_cold((unsigned) (L.n_ff / 32), (unsigned) (w64_cold_idx ? (cap_groups < cold_y_cap ? cap_groups : cold_y_cap) : cap_groups));
            const int32_t* ng_cold = w64_cold_idx ? w64_cold_cnt : n_groups;
#define STRATA_GU_FUSED_PDL_512_COLD(T) launch_pdl(native_gu_fused_kernel<T, 512, true>, gl_cold, dim3(512), sh, s, grp_ptr, grp_start, ng_cold, ent_tok, X, L, hq, w64_cold_idx)
#define STRATA_GU_FUSED_PDL_256_COLD_S16(T) launch_pdl(native_gu_fused_kernel<T, 256, true, false, true>, gl_cold, dim3(256), sh, s, grp_ptr, grp_start, ng_cold, ent_tok, X, L, hq, w64_cold_idx)
            switch (L.gu_type) {
                case 10: STRATA_GU_FUSED_PDL_512_COLD(10); break;
                case 11: STRATA_GU_FUSED_PDL_512_COLD(11); break;
                case 12: STRATA_GU_FUSED_PDL_512_COLD(12); break;
                case 13: STRATA_GU_FUSED_PDL_512_COLD(13); break;
#ifdef STRATA_Q6K_EXPERTS
                case 14: STRATA_GU_FUSED_PDL_512_COLD(14); break;
#endif
                case 23: STRATA_GU_FUSED_PDL_256_COLD_S16(23); break;
                case 42: STRATA_GU_FUSED_PDL_256_COLD_S16(42); break;
                default: break;
            }
#undef STRATA_GU_FUSED_PDL_256_COLD_S16
#undef STRATA_GU_FUSED_PDL_512_COLD
        } else
#endif
        if (nt512) {
            switch (L.gu_type) {
                case 8:  STRATA_GU_FUSED_PDL_512(8); break;
                case 10: STRATA_GU_FUSED_PDL_512(10); break;
                case 11: STRATA_GU_FUSED_PDL_512(11); break;
                case 12: STRATA_GU_FUSED_PDL_512(12); break;
                case 13: STRATA_GU_FUSED_PDL_512(13); break;
#ifdef STRATA_Q6K_EXPERTS
                case 14: STRATA_GU_FUSED_PDL_512(14); break;
#endif
                default: break;
            }
        } else if (strata::core::kqp_amd_dec() && L.n_embd == 2048 &&
                   (L.gu_type == 10 || L.gu_type == 11 || L.gu_type == 12 || L.gu_type == 13 || L.gu_type == 23 || L.gu_type == 42)) {
        // KQP AMD bit-exact 2-3 CTA/CU LNT=8 dual-row 16-lane sub-warp GU + 0-ULP INT8 WMMA for hot buckets (cnt >= min_cnt).
        const size_t sh8 = (size_t) 8 * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        const int raw_min = strata::core::kqp_amd_wmma_moe_min();
        const int wmma_min = raw_min <= 1 ? 1 : raw_min == 2 ? 2 : raw_min == 3 ? 3 : raw_min <= 4 ? 4 : raw_min <= 6 ? 6 : 8;
        const bool use_wmma_gu = strata::core::kqp_amd_wmma_moe() && L.had_block == 0 && L.tail_off == 0 &&
                                 kqp_hip_wmma_moe_type_ok(L.gu_type) && cap_entries >= wmma_min;
        if (use_wmma_gu) {
            auto launch_cold_gu = [&](auto tag) {
                constexpr int TG_C = decltype(tag)::value;
                switch (wmma_min - 1) {
                    case 1: native_gu_fused_kernel<TG_C, 256, false, false, true, 8, 1><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                    case 2: native_gu_fused_kernel<TG_C, 256, false, false, true, 8, 2><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                    case 3: native_gu_fused_kernel<TG_C, 256, false, false, true, 8, 3><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                    case 5: native_gu_fused_kernel<TG_C, 256, false, false, true, 8, 5><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                    case 7: native_gu_fused_kernel<TG_C, 256, false, false, true, 8, 7><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                    default: break;
                }
            };
            if (wmma_min > 1) {
                switch (L.gu_type) {
                    case 10: launch_cold_gu(std::integral_constant<int, 10>{}); break;
                    case 11: launch_cold_gu(std::integral_constant<int, 11>{}); break;
                    case 12: launch_cold_gu(std::integral_constant<int, 12>{}); break;
                    case 23: launch_cold_gu(std::integral_constant<int, 23>{}); break;
                    case 42: launch_cold_gu(std::integral_constant<int, 42>{}); break;
                    default: break;
                }
            }
            switch (L.gu_type) {
                case 10: moe_gu_wmma_exact_hip_kernel<10><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, wmma_min); break;
                case 11: moe_gu_wmma_exact_hip_kernel<11><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, wmma_min); break;
                case 12: moe_gu_wmma_q4k_exact_hip_kernel<<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, wmma_min); break;
                case 23: moe_gu_wmma_exact_hip_kernel<23><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, wmma_min); break;
                case 42: moe_gu_wmma_exact_hip_kernel<42><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, wmma_min); break;
                default: break;
            }
        } else
#endif
        switch (L.gu_type) {
            case 10: native_gu_fused_kernel<10, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 11: native_gu_fused_kernel<11, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 12: native_gu_fused_kernel<12, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 13: native_gu_fused_kernel<13, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 23: native_gu_fused_kernel<23, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 42: native_gu_fused_kernel<42, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: break;
        }
        } else if (strata::core::r9700_q4_moe_lds8() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_GU8", true) && L.n_embd == 2048 &&
                   (L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22)) {
        const size_t sh8 = (size_t) 8 * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 16:
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                if (strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_GU_R97", true) && L.n_embd == 2048 && L.tail_off == 0) {
                    native_gu_iq3_r97_kernel<16, 1, 99999, 8><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else
#endif
                native_gu_fused_kernel<16, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 17:
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                if (strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_GU_R97", true) && L.n_embd == 2048 && L.tail_off == 0) {
                    native_gu_iq3_r97_kernel<17, 1, 99999, 8><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else
#endif
                native_gu_fused_kernel<17, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 18:
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                if (strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_GU_R97", true) && L.n_embd == 2048 && L.tail_off == 0) {
                    native_gu_iq3_r97_kernel<18, 1, 99999, 8><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else
#endif
                native_gu_fused_kernel<18, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 21:
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                if (((strata::core::r9700_q4_moe_wmma() && cap_entries >= strata::core::r9700_q4_moe_wmma_min_e()) ||
                     (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
                      strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_WMMA_T64", true) && cap_entries >= 320)) &&
                    L.had_block == 0 && L.tail_off == 0 && (L.n_embd % 256) == 0 && (L.n_ff % 32) == 0) {
                    native_gu_wmma_iq3s_r97_kernel<1, 99999><<<gl, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
                           strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_HYBRID", false) &&
                           L.had_block == 0 && L.tail_off == 0 && L.n_embd == 2048 && (L.n_ff % 32) == 0 && cap_entries >= 48) {
                    native_gu_iq3_r97_kernel<21, 1, 3, 4><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                    native_gu_wmma_iq3s_r97_kernel<4, 99999><<<gl, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else if (strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_GU_R97", true) && L.n_embd == 2048 && L.tail_off == 0) {
                    native_gu_iq3_r97_kernel<21, 1, 99999, 8><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else
#endif
                native_gu_fused_kernel<21, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 22: native_gu_fused_kernel<22, 256, false, false, true, 8><<<gl, 256, sh8, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: break;
        }
        } else if (strata::core::rdna23_active() || strata::core::r9700_q4_active()) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        const bool copy16 = hip_exp_strided8_on() && L.n_embd == 2048;
#define STRATA_GU_RDNA_IQ(T) \
    if (copy16) native_gu_fused_kernel<T, 256, false, false, true, LDS_NT, 99999, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); \
    else native_gu_fused_kernel<T, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq)
#else
#define STRATA_GU_RDNA_IQ(T) native_gu_fused_kernel<T, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq)
#endif
        switch (L.gu_type) {
            case 8:  native_gu_fused_kernel<8, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 10: native_gu_fused_kernel<10, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 11: native_gu_fused_kernel<11, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 12: native_gu_fused_kernel<12, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 13: native_gu_fused_kernel<13, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#ifdef STRATA_Q6K_EXPERTS
            case 14: native_gu_fused_kernel<14, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#endif
            case 16: STRATA_GU_RDNA_IQ(16); break;
            case 17: STRATA_GU_RDNA_IQ(17); break;
            case 18: STRATA_GU_RDNA_IQ(18); break;
            case 19: STRATA_GU_FUSED_PDL(19); break;   // (gate/up type 19 is fused only since owner/gpu-rtxpro6000: its own launch, not the <22> default)
            case 20: native_gu_fused_kernel<20, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 21:
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                if (((strata::core::r9700_q4_moe_wmma() && cap_entries >= strata::core::r9700_q4_moe_wmma_min_e()) ||
                     (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
                      strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_WMMA_T64", true) && cap_entries >= 320)) &&
                    L.had_block == 0 && L.tail_off == 0 && (L.n_embd % 256) == 0 && (L.n_ff % 32) == 0) {
                    native_gu_wmma_iq3s_r97_kernel<1, 99999><<<gl, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else
#endif
                STRATA_GU_RDNA_IQ(21); break;
            case 23: native_gu_fused_kernel<23, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 29: STRATA_GU_RDNA_IQ(29); break;
            case 40: native_gu_fused_kernel<40, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 42: native_gu_fused_kernel<42, 256, false, false, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: STRATA_GU_RDNA_IQ(22); break;
        }
#undef STRATA_GU_RDNA_IQ
        } else {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
        // iq_sub64_on: the IQ gate/up types' 64-call rows (n_embd 2048) as 16-lane row pairs (NV64_SUB16)
        const bool sub64 = iq_sub64_gu(L);
#define STRATA_GU_FUSED_IQ(T) \
    if (sub64) launch_pdl(native_gu_fused_kernel<T, 256, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr); \
    else STRATA_GU_FUSED_PDL(T)
#else
#define STRATA_GU_FUSED_IQ(T) STRATA_GU_FUSED_PDL(T)
#endif
        switch (L.gu_type) {
            case 8:  STRATA_GU_FUSED_PDL(8); break;
            case 10: STRATA_GU_FUSED_PDL(10); break;
            case 11: STRATA_GU_FUSED_PDL(11); break;
            case 12: STRATA_GU_FUSED_PDL(12); break;
            case 13: STRATA_GU_FUSED_PDL(13); break;
#ifdef STRATA_Q6K_EXPERTS
            case 14: STRATA_GU_FUSED_PDL(14); break;
#endif
            case 16: STRATA_GU_FUSED_IQ(16); break;
            case 17: STRATA_GU_FUSED_IQ(17); break;
            case 18: STRATA_GU_FUSED_IQ(18); break;
            case 19: STRATA_GU_FUSED_IQ(19); break;
            case 20: STRATA_GU_FUSED_PDL(20); break;
            case 21: {
                static const bool wide = env_on("STRATA_AD102_IQ_GU512");
                if (wide && L.n_embd == 2048) STRATA_GU_FUSED_PDL_512(21);
                else STRATA_GU_FUSED_IQ(21);
                break;
            }
            case 23: STRATA_GU_FUSED_PDL(23); break;
            case 29: STRATA_GU_FUSED_IQ(29); break;
            case 40: {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
                static const bool sub16 = [] { const char* v = std::getenv("STRATA_NVFP4_GU_SUB16"); return !v || v[0] != '0'; }();
                if (iq_nvfp4_fast_unpack_on()) {
                    if (sub16 && L.n_embd == 2048 && L.n_ff == 512)
                        launch_pdl(native_gu_fused_kernel<40, 256, false, true, false, LDS_NT, 99999, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr);
                    else
                        launch_pdl(native_gu_fused_kernel<40, 256, false, false, false, LDS_NT, 99999, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr);
                } else if (sub16 && L.n_embd == 2048 && L.n_ff == 512)
                    launch_pdl(native_gu_fused_kernel<40, 256, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr);
                else
#endif
                    STRATA_GU_FUSED_PDL(40);
                break;
            }
            case 42: STRATA_GU_FUSED_PDL(42); break;
            default: STRATA_GU_FUSED_IQ(22); break;
        }
#undef STRATA_GU_FUSED_IQ
        }
#undef STRATA_GU_FUSED_PDL_512
#undef STRATA_GU_FUSED_PDL
        check("native_expert_grouped/gu fused");
    }
#endif
    // 147-verify STRATA_GU_SWIGLU=1: gate/up + SwiGLU + q8_1 in one launch where the CUDA layout's 16-lane kernel would run
    bool gs_done = false;
#if STRATA_EXP_LAYOUTS
    const bool gs_layout = !fused_gu && (em0 == 0 || (em0 >= 5 && kExpFallback == 0));
#else
    const bool gs_layout = true;
#endif
    if (gs_layout && !nib_layout(L) && g_exp_phase == 0 && !v1 && gu_swiglu_on() && !(expdec_mode() && !g_old_kernels && expdec_gu_ok(L))) {
        switch (L.gu_type) {
#define STRATA_GS(T) case T: gs_done = launch_gu_swiglu<T>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq); break;
            STRATA_GU_FMTS(STRATA_GS)
#undef STRATA_GS
            default: break;
        }
        if (gs_done) check("native_expert_grouped/gu+swiglu");
    }
    {   // BW-MEASURE: which gate/up form ran: 1 = fused gate/up/SwiGLU/q8_1 (em 8), 2 = GU_SWIGLU one launch, 3 = separate gate/up + SwiGLU launches
#if STRATA_EXP_LAYOUTS
        const int gu_form = fused_gu ? 1 : (gs_done ? 2 : 3);
#else
        const int gu_form = gs_done ? 2 : 3;
#endif
        strata::dispatch::kernel(strata::dispatch::kExpert, gu_form, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
    }
#if STRATA_EXP_LAYOUTS
    if (g_exp_phase != 2 && !fused_gu && !gs_done) {
#else
    if (g_exp_phase != 2 && !gs_done) {
#endif
#if STRATA_EXP_LAYOUTS
    const bool lds_gu = !nib_layout(L) && (em0 == 5 || em0 == 6 || em0 == 7 || em0 == 8) && ((kExpLds16 && L.gu_type == 16) || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23);
    if (lds_gu) {
        const dim3 gl((unsigned) ((2 * L.n_ff + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 16: if (em0 >= 7) native_gu_lds_kernel<16, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<16, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<16, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 18: if (em0 >= 7) native_gu_lds_kernel<18, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<18, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<18, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 21: if (em0 >= 7) native_gu_lds_kernel<21, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<21, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<21, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 23: if (em0 >= 7) native_gu_lds_kernel<23, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<23, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            default: if (em0 >= 7) native_gu_lds_kernel<22, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<22, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<22, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        }
    } else {
    const int em = em0 >= 5 ? kExpFallback : em0;
    const dim3 ggu_amd((unsigned) ((2 * L.n_ff + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define STRATA_GU_AMD(T) \
    case T: if (em == 1) native_gu_amd_kernel<T, 1><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else if (em == 4) native_gu_amd_kernel<T, 4><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else native_gu_amd_kernel<T, 2><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    // the AMD layouts cover the IQ packs' gate/up types; Unsloth's Q4_K / Q5_K take the CUDA layout below
    const bool amd_gu = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 19 || L.gu_type == 21 || L.gu_type == 22 ||
                        L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42;
    if ((em == 1 || em == 2 || em == 4) && amd_gu && !nib_layout(L)) {
        switch (L.gu_type) {
            STRATA_GU_AMD(16) STRATA_GU_AMD(17) STRATA_GU_AMD(18) STRATA_GU_AMD(19) STRATA_GU_AMD(21) STRATA_GU_AMD(22) STRATA_GU_AMD(23)
            STRATA_GU_AMD(29) STRATA_GU_AMD(42)
        }
    } else
#undef STRATA_GU_AMD
#endif
#if STRATA_EXPERT_NIBBLE_BUILT
    if (nib_layout(L))   // STRATA_EXPERT_NIBBLE: a converted layer's VRAM slots, native_gu_multi_kernel's grid and bits
        launch_gu_nib(L, dim3((unsigned) (strata::core::nibble::kRows / 16), (unsigned) gy), s, grp_ptr, grp_start,
                      n_groups, ent_tok, X, gate, up);
    else
#endif
    if (!expdec_gu(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up))   // STRATA_EXPDEC=1
    switch (L.gu_type) {
#define STRATA_GU(T) case T: launch_gu<T>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        STRATA_GU_FMTS(STRATA_GU)
#undef STRATA_GU
        default: std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type); std::exit(1);
    }
#if STRATA_EXP_LAYOUTS
    }
#endif
    check("native_expert_grouped/gu");
    if (g_exp_phase == 3) return;   // the bench: gate/up only
    const long long nh = (long long) cap_entries * L.n_ff;
#if defined(STRATA_HIP_GFX906)
    // gfx906: the separate SwiGLU and q8_1 passes stay the default (the A/B baseline); the RDNA one-pass
    // kernel (bitwise the same) with STRATA_HIP_SWIGLU_FUSED=1
    static const bool sw_fused = env_on("STRATA_HIP_SWIGLU_FUSED");
    const bool sw_v1 = v1 || !sw_fused;
#else
    const bool sw_v1 = v1;
#endif
    // APR: Hadamard-folded down weights take the rotated h, so h exists as floats first (the separate passes)
    if (sw_v1 || L.had_block > 0) {
        swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        if (L.had_block > 0)   // APR: the down weights are Hadamard-folded, so is their input (in place, every entry row)
            hadamard_rows(h, h, cap_entries, L.n_ff, L.had_block, L.d_signs, s);
        quantize_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(h, hq, nh);
    } else {
        swiglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                (int) L.n_ff, hq);
    }
    check("native_expert_grouped/swiglu");
    }
    if (g_exp_phase == 1) return;
    const bool tq_sub8 = (L.d_type == 144 || L.d_type == 146) && !g_old_kernels && !g_no_sub16_gu && L.n_ff == 640 && (tq_stage_on() || tq_sub8_on());   // the trellis down rows as 8-lane rows
    // iq_sub64_d: the IQ types' 16-call down rows at FF 512 as 8-lane rows (launch_down's NV16_SUB8 kernel), 32 a block
    const int d_rows = iq_sub64_d(L) ? 32 :
                       (!g_old_kernels && !g_no_sub16_gu && L.n_ff == 640) ? (L.d_type == 20 || L.d_type == 40 || tq_sub8 ? 32 : (L.d_type == 42 ? 16 : 8)) : 8;
    const int tq_ch = tq_sub8 ? tq_row_chunks() : 1;   // the staged trellis down kernel takes this many 32-row chunks a block
    const dim3 gd((unsigned) (((L.n_embd + d_rows - 1) / d_rows + tq_ch - 1) / tq_ch), (unsigned) gy);
#if STRATA_DOWN_WS_BUILT
    if (down_ws_on(L)) {   // STRATA_DOWN_WS=1 (cc 6.0): the staged down rows, bitwise native_down_multi_kernel's
        launch_down_ws(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        check("native_expert_grouped/down ws");
        return;
    }
#endif
    if (sm86_down_ws(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out)) {
        check("native_expert_grouped/down sm86_ws");
        return;
    }
#if STRATA_EXP_LAYOUTS
    const int em0d = sm75_down_em(em0, cap_groups);
    int dev_d = 0;
    cudaGetDevice(&dev_d);
    // gfx1151: the LDS down kernel is slower than the CUDA layout for IQ4_NL (86 vs 63 us, 24 groups) and faster for Q2_0 (-18%)
    const bool lds_down_ok = L.n_ff <= 4096 &&
                             (L.d_type == 8 || L.d_type == 10 || L.d_type == 11 || L.d_type == 12 || L.d_type == 13 ||
#ifdef STRATA_Q6K_EXPERTS
                              L.d_type == 14 ||
#endif
                              L.d_type == 16 || L.d_type == 17 || L.d_type == 18 || L.d_type == 21 ||
                              L.d_type == 22 || L.d_type == 23 ||
                              L.d_type == 42 || L.d_type == 40 || (L.d_type == 20 && !gfx1151_exp8(dev_d)));
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const bool exp8_expdec_dn = (em0d == 7 || em0d == 8) && (s8_converted || hip_exp8_expdec_down_on()) && expdec_mode() && !g_old_kernels &&
                                expdec_down_ok(L);
#else
    const bool exp8_expdec_dn = false;
#endif
    if ((em0d == 7 || em0d == 8) && lds_down_ok && !exp8_expdec_dn) {
        const dim3 gl((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
#define STRATA_DOWN_LDS_PDL(T) launch_pdl(native_down_lds_kernel<T>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
#define STRATA_DOWN_LDS_PDL_H(T) launch_pdl(native_down_lds_kernel<T, 256, false, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
#define STRATA_DOWN_LDS_PDL_512(T) launch_pdl(native_down_lds_kernel<T, 512>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
        if (w64_tc_hot_dn) {
            const int cold_y_cap = w64_kqp_bucketed ? 128 : 96;
            const dim3 gl_cold((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB),
                               (unsigned) (w64_cold_idx ? (cap_groups < cold_y_cap ? cap_groups : cold_y_cap) : cap_groups));
            const int32_t* ng_cold = w64_cold_idx ? w64_cold_cnt : n_groups;
#define STRATA_DOWN_LDS_PDL_512_COLD(T) launch_pdl(native_down_lds_kernel<T, 512, true>, gl_cold, dim3(512), sh, s, grp_ptr, grp_start, ng_cold, ent_dst, hq, L, out, w64_cold_idx)
#define STRATA_DOWN_LDS_PDL_256_COLD(T) launch_pdl(native_down_lds_kernel<T, 256, true>, gl_cold, dim3(256), sh, s, grp_ptr, grp_start, ng_cold, ent_dst, hq, L, out, w64_cold_idx)
#define STRATA_DOWN_LDS_PDL_256_COLD_H(T) launch_pdl(native_down_lds_kernel<T, 256, true, false, true>, gl_cold, dim3(256), sh, s, grp_ptr, grp_start, ng_cold, ent_dst, hq, L, out, w64_cold_idx)
            switch (L.d_type) {
                case 10: STRATA_DOWN_LDS_PDL_256_COLD(10); break;
                case 11: STRATA_DOWN_LDS_PDL_256_COLD(11); break;
                case 12: STRATA_DOWN_LDS_PDL_512_COLD(12); break;
                case 13: STRATA_DOWN_LDS_PDL_512_COLD(13); break;
#ifdef STRATA_Q6K_EXPERTS
                case 14: STRATA_DOWN_LDS_PDL_512_COLD(14); break;
#endif
                case 23: STRATA_DOWN_LDS_PDL_256_COLD(23); break;
                case 42: STRATA_DOWN_LDS_PDL_256_COLD(42); break;
                default: break;
            }
#undef STRATA_DOWN_LDS_PDL_256_COLD_H
#undef STRATA_DOWN_LDS_PDL_256_COLD
#undef STRATA_DOWN_LDS_PDL_512_COLD
        } else
#endif
        if (gu_nt512() && L.n_embd == 2048 && (L.d_type == 8 || L.d_type == 12 || L.d_type == 13
#ifdef STRATA_Q6K_EXPERTS
                                               || L.d_type == 14
#endif
                                               )) {   // K-quant / Q8_0 down of Qwen4's width: 16 warps a block (STRATA_GU_NT512=1)
            switch (L.d_type) {
                case 8:  STRATA_DOWN_LDS_PDL_512(8); break;
                case 12: STRATA_DOWN_LDS_PDL_512(12); break;
                case 13: STRATA_DOWN_LDS_PDL_512(13); break;
#ifdef STRATA_Q6K_EXPERTS
                case 14: STRATA_DOWN_LDS_PDL_512(14); break;
#endif
                default: break;
            }
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
        } else if (iq3_sh9_env() && iq3_sh9_nt512_ok(true) && sh9_dev_cc_ok() && L.n_embd == 2048 && L.n_ff == 512 &&
                   cap_groups > 8 && moe_sh9_iq_type_ok(L.d_type)) {
            switch (L.d_type) {
                case 18: launch_pdl(native_down_lds_iq_sh9_kernel<18, false>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                case 21: launch_pdl(native_down_lds_iq_sh9_kernel<21, false>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                case 22: launch_pdl(native_down_lds_iq_sh9_kernel<22, false>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                case 23: launch_pdl(native_down_lds_iq_sh9_kernel<23, false>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const uint8_t*) nullptr, (const block_q8_1*) nullptr, (float*) nullptr, 0); break;
                default: break;
            }
#endif
        } else {
        const int halo_sub512 = (strata::core::halo_q4_fast() || strata::core::r9700_q4_active() || strata::core::kqp_amd_dec()) ? 1 : 0;
        const bool kqp_sub8 = (strata::core::kqp_amd_dec() || strata::core::rdna23_active()) && L.n_ff == 512;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        const int raw_min_d = strata::core::kqp_amd_wmma_moe_min();
        const int wmma_min_d = raw_min_d <= 1 ? 1 : raw_min_d == 2 ? 2 : raw_min_d == 3 ? 3 : raw_min_d <= 4 ? 4 : raw_min_d <= 6 ? 6 : 8;
        const bool use_wmma_dn = strata::core::kqp_amd_wmma_moe() && L.n_ff == 512 && L.had_block == 0 && L.tail_off == 0 &&
                                 kqp_hip_wmma_moe_type_ok(L.d_type) && cap_entries >= wmma_min_d;
        if (use_wmma_dn) {
            auto launch_cold_dn = [&](auto tag) {
                constexpr int TD_C = decltype(tag)::value;
                constexpr bool kHaloC = (TD_C == 12);
                constexpr bool kSub8C = !kHaloC;
                switch (wmma_min_d - 1) {
                    case 1: native_down_lds_kernel<TD_C, 256, false, false, kHaloC, LDS_NT, kSub8C, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                    case 2: native_down_lds_kernel<TD_C, 256, false, false, kHaloC, LDS_NT, kSub8C, 2><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                    case 3: native_down_lds_kernel<TD_C, 256, false, false, kHaloC, LDS_NT, kSub8C, 3><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                    case 5: native_down_lds_kernel<TD_C, 256, false, false, kHaloC, LDS_NT, kSub8C, 5><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                    case 7: native_down_lds_kernel<TD_C, 256, false, false, kHaloC, LDS_NT, kSub8C, 7><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                    default: break;
                }
            };
            if (wmma_min_d > 1) {
                switch (L.d_type) {
                    case 10: launch_cold_dn(std::integral_constant<int, 10>{}); break;
                    case 11: launch_cold_dn(std::integral_constant<int, 11>{}); break;
                    case 12: launch_cold_dn(std::integral_constant<int, 12>{}); break;
                    case 23: launch_cold_dn(std::integral_constant<int, 23>{}); break;
                    case 42: launch_cold_dn(std::integral_constant<int, 42>{}); break;
                    default: break;
                }
            }
            const dim3 gdn32((unsigned) ((L.n_embd + 31) / 32), (unsigned) cap_groups);
            const dim3 gdn16((unsigned) ((L.n_embd + 15) / 16), (unsigned) cap_groups);
            switch (L.d_type) {
                case 10: moe_down_wmma_exact_hip_kernel<10><<<gdn32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, wmma_min_d); break;
                case 11: moe_down_wmma_exact_hip_kernel<11><<<gdn32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, wmma_min_d); break;
                case 12: moe_down_wmma_q4k_exact_hip_kernel<<<gdn16, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, wmma_min_d); break;
                case 23: moe_down_wmma_exact_hip_kernel<23><<<gdn32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, wmma_min_d); break;
                case 42: moe_down_wmma_exact_hip_kernel<42><<<gdn32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, wmma_min_d); break;
                default: break;
            }
        } else {
#endif
#define STRATA_DOWN_LDS_PDL_S8(T) launch_pdl(native_down_lds_kernel<T, 256, false, false, false, LDS_NT, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
        // iq_sub64_on: the IQ down types' 16-call rows (FF 512) as 8-lane rows (NV16_SUB8; the same 64-row blocks)
        const bool sub64 = iq_sub64_d(L);
#define STRATA_DOWN_LDS_IQ(T) \
    if (sub64) launch_pdl(native_down_lds_kernel<T, 256, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr); \
    else STRATA_DOWN_LDS_PDL(T)
#else
#define STRATA_DOWN_LDS_IQ(T) STRATA_DOWN_LDS_PDL(T)
#endif
        switch (L.d_type) {
            case 8:  if (halo_sub512) STRATA_DOWN_LDS_PDL_H(8); else STRATA_DOWN_LDS_PDL(8); break;
            case 10: if (kqp_sub8) STRATA_DOWN_LDS_PDL_S8(10); else STRATA_DOWN_LDS_PDL(10); break;
            case 11: if (kqp_sub8) STRATA_DOWN_LDS_PDL_S8(11); else STRATA_DOWN_LDS_PDL(11); break;
            case 12: if (halo_sub512) STRATA_DOWN_LDS_PDL_H(12); else STRATA_DOWN_LDS_PDL(12); break;
            case 13: if (halo_sub512) STRATA_DOWN_LDS_PDL_H(13); else STRATA_DOWN_LDS_PDL(13); break;
#ifdef STRATA_Q6K_EXPERTS
            case 14: if (halo_sub512) STRATA_DOWN_LDS_PDL_H(14); else STRATA_DOWN_LDS_PDL(14); break;
#endif
            case 16: STRATA_DOWN_LDS_IQ(16); break;
            case 17: STRATA_DOWN_LDS_IQ(17); break;
            case 18:
#if defined(STRATA_Q4_LITE) && defined(STRATA_HIP_GFX906)
                // gfx906 (PR #11512): 8-lane sub-warp rows (NV16_SUB8) are ~25% faster on IQ3_XXS down
                // with bitwise-equal sums (0 differing words / 0 ULP on MI50 native_grouped_parity).
                launch_pdl(native_down_lds_kernel<18, 256, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
#else
                STRATA_DOWN_LDS_IQ(18);
#endif
                break;
            case 20: STRATA_DOWN_LDS_PDL(20); break;
            case 21: {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                if (((strata::core::r9700_q4_moe_wmma() && cap_entries >= strata::core::r9700_q4_moe_wmma_min_e()) ||
                     (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
                      strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_WMMA_T64", true) && cap_entries >= 320)) &&
                    L.had_block == 0 && L.tail_off == 0 && (L.n_ff % 256) == 0 && (L.n_embd % 64) == 0) {
                    const dim3 gdn((unsigned) ((L.n_embd + 63) / 64), (unsigned) cap_groups);
                    native_down_wmma_iq3s_r97_kernel<1, 99999><<<gdn, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                } else if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
                           strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_HYBRID", false) &&
                           L.had_block == 0 && L.tail_off == 0 && L.n_ff == 512 && (L.n_embd % 64) == 0 && cap_entries >= 48) {
                    const dim3 gdn((unsigned) ((L.n_embd + 63) / 64), (unsigned) cap_groups);
                    native_down_iq3s_r97_kernel<1, 3><<<gl, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                    native_down_wmma_iq3s_r97_kernel<4, 99999><<<gdn, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                } else if (strata::core::r9700_q4_moe_lds8() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_DN16", true) && L.n_ff == 512) {
                    native_down_iq3s_r97_kernel<1, 99999><<<gl, 256, 0, s>>>(
                        grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                } else
#endif
                {
                    static const bool wide = env_on("STRATA_AD102_IQ_DOWN512");
                    static const bool fixed = env_on("STRATA_AD102_IQ_FIXED");
                    if (fixed && L.n_embd == 2048 && L.n_ff == 512) {
                        if (wide) launch_pdl(native_down_lds_kernel<21, 512, false, false, false, LDS_NT, false, 99999, true>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
                        else launch_pdl(native_down_lds_kernel<21, 256, false, false, false, LDS_NT, false, 99999, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
                    } else if (wide && L.n_embd == 2048 && L.n_ff == 512) STRATA_DOWN_LDS_PDL_512(21);
                    else STRATA_DOWN_LDS_IQ(21);
                }
                break;
            }
            case 22: STRATA_DOWN_LDS_IQ(22); break;
            case 23: if (kqp_sub8) STRATA_DOWN_LDS_PDL_S8(23); else STRATA_DOWN_LDS_PDL(23); break;
            case 40: {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
                static const bool sub8 = [] { const char* v = std::getenv("STRATA_NVFP4_DOWN_SUB8"); return !v || v[0] != '0'; }();
                if (iq_nvfp4_fast_unpack_on()) {
                    if (sub8 && L.n_ff == 512)
                        launch_pdl(native_down_lds_kernel<40, 256, false, true, false, LDS_NT, false, 99999, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
                    else
                        launch_pdl(native_down_lds_kernel<40, 256, false, false, false, LDS_NT, false, 99999, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
                } else if (sub8 && L.n_ff == 512)
                    launch_pdl(native_down_lds_kernel<40, 256, false, true>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
                else
#endif
                    STRATA_DOWN_LDS_PDL(40);
                break;
            }
            default: if (kqp_sub8 && L.d_type == 42) STRATA_DOWN_LDS_PDL_S8(42); else STRATA_DOWN_LDS_PDL(42); break;
        }
#undef STRATA_DOWN_LDS_IQ
#undef STRATA_DOWN_LDS_PDL_S8
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        }
#endif
        }
#undef STRATA_DOWN_LDS_PDL_512
#undef STRATA_DOWN_LDS_PDL_H
#undef STRATA_DOWN_LDS_PDL
        check("native_expert_grouped/down");
        return;
    }
    const int em = em0d >= 5 ? kExpFallback : em0d;
    const dim3 gd_amd((unsigned) ((L.n_embd + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define STRATA_D_AMD(T) \
    case T: if (em == 1) native_down_amd_kernel<T, 1><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else if (em == 4) native_down_amd_kernel<T, 4><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else native_down_amd_kernel<T, 2><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    // the AMD layouts cover the IQ packs' down types; the others (Unsloth's Q4_K / Q5_K / Q5_1 / Q8_0) take the
    // CUDA layout below
    if ((em == 1 || em == 2 || em == 4) && (L.d_type == 20 || L.d_type == 23 || L.d_type == 42)) {
        switch (L.d_type) {
            STRATA_D_AMD(20) STRATA_D_AMD(23) STRATA_D_AMD(42)
        }
    } else
#undef STRATA_D_AMD
#endif
    if (!expdec_down(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out))   // STRATA_EXPDEC=1
    switch (L.d_type) {
#define STRATA_DOWN(T) case T: launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        STRATA_D_FMTS(STRATA_DOWN)
#undef STRATA_DOWN
        default: std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type); std::exit(1);
    }
    check("native_expert_grouped/down");
}

bool native_expert_grouped_atomic_r97(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                      const int32_t* grp_start, const int32_t* n_groups,
                                      const int32_t* ent_dst, const int32_t* ent_tok, const float* ent_w,
                                      int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                      void* scratch, float* bo_out, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_active() || strata::core::r9700_q4_exact()) return false;
    if (L.had_block != 0 || L.tail_off != 0 || L.n_embd != 2048 || L.n_ff != 512) return false;
    // X6.3: extend R9700 MOE_ATOMIC_COMBINE to Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), IQ4_XS (23) alongside IQ3_S/IQ3_XXS/IQ2_S
    if (L.d_type != 21 && L.d_type != 18 && L.d_type != 22 &&
        L.d_type != 10 && L.d_type != 11 && L.d_type != 12 && L.d_type != 13 && L.d_type != 23) return false;
    if (cap_groups <= 0 || cap_entries <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    const block_q8_1* X = (const block_q8_1*) x_q8_1;
    block_q8_1* hq = (block_q8_1*) scratch;
    // Launch full cap_groups in grid.y so VSORT=2 heavy experts (g=0,1,...) never pair statically with g=64!
    const unsigned gy_c = (unsigned) cap_groups;
    const dim3 gl_gu((unsigned) (L.n_ff / 32), gy_c);
    const dim3 gl_dn((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), gy_c);
    static const int atomic_wmma_min_e = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_MOE_ATOMIC_WMMA_MIN_E", 320);
    static const bool atomic_wmma_hybrid = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_ATOMIC_HYBRID", true);
    const bool use_iq3s_wmma = (atomic_wmma_min_e > 0 && cap_entries >= atomic_wmma_min_e);
    const bool use_compact_gu = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_COMPACT_GU", true);
    if (L.gu_type == 21 && use_iq3s_wmma) {
        if (atomic_wmma_hybrid) {
            native_gu_iq_compact_r97_kernel<21, 6, 1, 3><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
            native_gu_wmma_iq3s_r97_kernel<4, 99999><<<gl_gu, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        } else {
            native_gu_wmma_iq3s_r97_kernel<1, 99999><<<gl_gu, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        }
    } else if (use_compact_gu && (L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22)) {
        switch (L.gu_type) {
            case 16: native_gu_iq_compact_r97_kernel<16, 6><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 17: native_gu_iq_compact_r97_kernel<17, 6><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 18: native_gu_iq_compact_r97_kernel<18, 6><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 21: native_gu_iq_compact_r97_kernel<21, 6><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 22: native_gu_iq_compact_r97_kernel<22, 6><<<gl_gu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: break;
        }
    } else {
        // Fallback GU for K-quants & IQ formats (Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ1_M) via native_gu_fused_kernel
        const dim3 gl_full((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 8:  native_gu_fused_kernel<8, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 10: native_gu_fused_kernel<10, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 11: native_gu_fused_kernel<11, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 12: native_gu_fused_kernel<12, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 13: native_gu_fused_kernel<13, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#ifdef STRATA_Q6K_EXPERTS
            case 14: native_gu_fused_kernel<14, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#endif
            case 29: native_gu_fused_kernel<29, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 23: native_gu_fused_kernel<23, 256, false, false, true><<<gl_full, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: return false;
        }
    }
    if (L.d_type == 21 && use_iq3s_wmma) {
        const dim3 gdn_w((unsigned) ((L.n_embd + 63) / 64), gy_c);
        if (atomic_wmma_hybrid) {
            native_down_iq_r97_kernel<21, 16, true, 1, 3><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out);
            native_down_wmma_iq3s_r97_kernel<4, 99999, true><<<gdn_w, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, bo_out, ent_tok, ent_w);
        } else {
            native_down_wmma_iq3s_r97_kernel<1, 99999, true><<<gdn_w, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, bo_out, ent_tok, ent_w);
        }
    } else {
        switch (L.d_type) {
            case 10: native_down_iq_r97_kernel<10, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            case 11: native_down_iq_r97_kernel<11, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            case 12: native_down_iq_r97_kernel<12, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            case 13: native_down_iq_r97_kernel<13, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            case 21: native_down_iq_r97_kernel<21, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            case 18: native_down_iq_r97_kernel<18, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            case 22: native_down_iq_r97_kernel<22, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            case 23: native_down_iq_r97_kernel<23, 16, true><<<gl_dn, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, ent_w, hq, L, bo_out); break;
            default: return false;
        }
    }
    check("native_expert_grouped_atomic_r97");
    return true;
#else
    (void) L; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) ent_tok; (void) ent_w;
    (void) cap_groups; (void) cap_entries; (void) x_q8_1; (void) scratch; (void) bo_out; (void) stream;
    return false;
#endif
}

