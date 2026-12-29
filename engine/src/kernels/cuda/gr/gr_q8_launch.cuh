// gr: Q8_0 mode switches and launch dispatch - launch_q8, launch_q8_t and the fast/bf16tc modes

#pragma once


static int hc_q8_tc_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    if (env == 0) return 0;
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (ok[dev] == 0) {
        int ma = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    if (ok[dev] <= 0) return 0;
    return env > 0 ? env : 1;   // default 1 (exact gr_down_q8_fast + 320-CTA uint4 INT8 TC gr_up_q8_tc) on sm_80+ CUDA (STRATA_HC_Q8_TC=0 disables)
#endif
}

static bool hc_q8_sm80_fast() {
#if defined(__HIPCC__)
    return false;
#else
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int ma = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    return ok[dev] > 0;
#endif
}

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
// Opt-in 0-ULP decoupled Q8_0 HC up path (STRATA_HC_Q8_UP_FAST=1 with 4-CTA DSM cluster, =2 without cluster).
// Pairs exact-FP32 launch_down_fast_pfs<T> (stacks automatically with STRATA_GR_DOWN_NOSPILL=1) with
// gr_up_q8_tc_q4_fast_kernel (FROM_MID=false at T=1, gr_mid + FROM_MID=true at T>=2).
static int hc_q8_up_fast_mode() {
    if constexpr (N != 2048 || HC != 4 || LR != 256) return 0;
    if (!strata::core::q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_HC_Q8_UP_FAST");
    if (v == nullptr || v[0] == '\0') return 0;
    const int x = std::atoi(v);
    return x > 0 ? x : 0;
}

static bool hc_q8_up_fast_sm80_ok() {
    static std::atomic<int> bin_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = bin_ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<1, false, false>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? 1 : -1;
        bin_ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool FROM_MID>
static bool hc_q8_up_fast_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(THREADS, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool FROM_MID>
static void launch_hc_q8_up_fast(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st,
                                 bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_q8_up_fast_cluster_ok<T, FROM_MID>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (FROM_MID) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, m, part, ssg) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (FROM_MID) {
        launch_pdl(gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false>, dim3(UP8_BLOCKS), dim3(THREADS), 0, st, m, part, ssg);
    } else {
        gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    }
}
#endif

static int hc_q8_bf16tc_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_BF16TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    if (env == 0) return 0;
    if (!hc_q8_sm80_fast()) return 0;
    return env > 0 ? env : 1;   // fallback when STRATA_HC_Q8_TC=0
#endif
}

// STRATA_GR_DOWN_RPW=1|2|4 (default 1 for T = 1, 4 for windows; the variable sets every T): rows per warp of the down kernel; fewer rows per warp = more blocks (the T = 1 decode read runs 72 blocks on a 170-SM card).  The per-row arithmetic does not depend on it.
// STRATA_GR_DOWN_NOSPILL=1 (opt-in, default 0, CUDA only): zero-spill 0-ULP per-T schedule when STRATA_GR_DOWN_RPW is unset (T=1 orig rpw=1, T=2 nospill rpw=1 prefetch, T=3..7 orig rpw=2, T=8 nospill rpw=2 streaming; STACK:0 LOCAL:0 on sm_86 and sm_120).
template <int T>
static void launch_down_fast_pfs(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    static const int rpw_env = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_RPW");
        if (v == nullptr) return -1;
        const int x = std::atoi(v);
        return (x == 1 || x == 2) ? x : 4;
    }();
#if !defined(__HIPCC__)
    static const bool nospill_env = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_NOSPILL");
        return v != nullptr && v[0] == '1';
    }();
    if (rpw_env < 0 && nospill_env) {
        if constexpr (T == 1) {
            gr_down_q8_fast_kernel<1, 1, true><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else if constexpr (T == 2) {
            gr_down_q8_nospill_kernel<2, 1, false><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else if constexpr (T <= 7) {
            gr_down_q8_fast_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            gr_down_q8_nospill_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        }
        return;
    }
#endif
    const int rpw = (rpw_env > 0) ? rpw_env : (T == 1 ? 1 : 4);
    if (rpw == 2) gr_down_q8_fast_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else if (rpw == 1) gr_down_q8_fast_kernel<T, 1, true><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else gr_down_q8_fast_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
}

template <int T> void launch_q8_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf,
                                  int stamp_i0) {
    // High-wave coalesced INT8 TC path (default on sm_80+ CUDA; STRATA_HC_Q8_TC=0 disables, =1 uses fast down + TC up,
    // =2 uses TC down (336 CTAs, uint2 coalesced) + TC up (320 CTAs, uint4 coalesced)).
    const int tc_mode = hc_q8_tc_mode();
#if defined(STRATA_Q4_OPT)
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) ||
                      ((LR / 32) <= WARPS && PR % 4 == 0 && (Q8_NKC * PR + Q8_NKC + HC + (LR / 32) + LR / 4) <= D),
                      "q4_lite HC Q8 scratch layout exceeds allocation");
        const bool q4_sm80_bin = []() -> bool {
#if defined(__HIPCC__)
            return false;
#else
            static std::atomic<int> bin_ok[64]{};
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
            int cur = bin_ok[dev].load(std::memory_order_acquire);
            if (cur == 0) {
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const bool ok = cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_8_kernel<1, false>) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
                if (!ok) (void) cudaGetLastError();
                if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                cur = ok ? 1 : -1;
                bin_ok[dev].store(cur, std::memory_order_release);
            }
            return cur > 0;
#endif
        }();
#if !defined(__HIPCC__)
        if (fused_gr_hc_soa128_enabled() &&
            hc_soa128_lookup(m.a[0].q8_down) == 1 &&
            hc_soa128_lookup(m.a[0].q8_up) == 3) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            gr_down_q8_soa128_kernel<T><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            gr_up_q8_soa128_fp32_kernel<T><<<UP_SOA_BLOCKS, UP_SOA_THREADS, 0, st>>>(m, part, ssg);
            return;
        }
        if (tc_mode == 1 && fused_gr_hc_soa128_enabled() &&
            (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
            hc_soa128_lookup(m.a[0].q8_down) == 1 &&
            hc_soa128_lookup(m.a[0].q8_up) == 2) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            gr_down_q8_soa128_kernel<T><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            launch_pdl(gr_mid_q8_tc_q4_fast_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
            launch_gr_up_soa4<T>(m, part, ssg, st);
            return;
        }
        const int fast_mode = hc_q8_fast_mode();
        if (tc_mode == 1 && fast_mode > 0 && q4_sm80_bin &&
            (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(m.a[0].q8_up) & 15u) == 0) {
            const bool use_cl = (fast_mode == 1);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if constexpr (T <= 2) {
                gr_down_q8_q4_kernel<T, 1, false><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_down_q8_q4_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T <= 2) {
                launch_gr_up_q4_fast<T, false>(m, part, ssg, st, use_cl);
            } else {
                launch_pdl(gr_mid_q8_tc_q4_fast_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
                launch_gr_up_q4_fast<T, true>(m, part, ssg, st, use_cl);
            }
            return;
        }
#endif
        if (tc_mode == 1 && q4_sm80_bin && (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 && hc_q8_sm120_q4_opt()) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if constexpr (T <= 2) {
                gr_down_q8_q4_kernel<T, 1, false><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_down_q8_q4_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T <= 2) {
                gr_up_q8_tc_q4_8_kernel<T, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_mid_q8_tc_q4_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
                gr_up_q8_tc_q4_8_kernel<T, true><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
            }
            return;
        }
    }
#endif
    if (tc_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (tc_mode >= 2) {
            gr_down_q8_tc_kernel<T><<<dim3(LR / 16 + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
        if constexpr (N == 2048 && HC == 4 && LR == 256) {
            const int up_fast = hc_q8_up_fast_mode();
            if (up_fast > 0 && hc_q8_up_fast_sm80_ok() &&
                (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(m.a[0].q8_up) & 15u) == 0) {
                const bool use_cl = (up_fast == 1);
                if constexpr (T == 1) {
                    launch_hc_q8_up_fast<1, false>(m, part, ssg, st, use_cl);
                } else {
                    gr_mid_q8_tc_q4_fast_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
                    launch_hc_q8_up_fast<T, true>(m, part, ssg, st, use_cl);
                }
                return;
            }
        }
#endif
        gr_up_q8_tc_kernel<T><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    // Default on sm_80+ CUDA: exact-FP32 gr_down_q8_fast<T, 4, true> (fastest at T=1..8) + BF16 Tensor Core
    // gr_up_q8_bf16tc_kernel (full FP32 exponent range on SiLU(lo), bit-exact int8->bf16 LUT, coalesced weights;
    // STRATA_HC_Q8_BF16TC=0 falls back to scalar gr_up_q8_fast, =2 also uses BF16 TC for down).
    const int bf_mode = hc_q8_bf16tc_mode();
    if (bf_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (bf_mode >= 2) {
            gr_down_q8_bf16tc_kernel<T><<<dim3(LR / 32 + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_q8_bf16tc_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    // On CUDA sm_80+, default to the exact-FP32-activation gr_down_q8_fast_kernel<T, 4, true> + gr_up_q8_fast_kernel
    // (transposed butterfly + prefetched Q8_0 weights; beats BF16 HC across T=1..8 with 0 KLD loss on force_check.py).
    static const int ts_env = [] { const char* v = std::getenv("STRATA_TSUM"); return v ? std::atoi(v) : -1; }();
    static const int pfs_env = [] { const char* v = std::getenv("STRATA_GR_Q8_PFS"); return v ? std::atoi(v) : -1; }();
    static const int down_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_DOWN_MODE");
        const int x = v ? std::atoi(v) : 0;
        return (x == 1 || x == 2) ? x : 0;
    }();
    static const int up_cols = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_COLS");
        const int x = v ? std::atoi(v) : 0;
        return (x == 16 || x == 8 || x == 4 || x == 2) ? x : 0;
    }();
    static const int up_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_MODE");
        return (v && std::atoi(v) == 2) ? 2 : 1;
    }();
    const bool ts = (ts_env >= 0) ? (ts_env != 0) : hc_q8_sm80_fast();
    const bool pfs = (pfs_env >= 0) ? (pfs_env != 0) : hc_q8_sm80_fast();
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if (ts && pfs) launch_down_fast_pfs<T>(m, part, ssg, st);
    else if (ts) {
#if !defined(__HIPCC__)
        if (down_mode == 2) gr_down_q8_sm70_v2_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else if (down_mode == 1) gr_down_q8_sm70_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else gr_down_q8_fast_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
#else
        if (down_mode == 1) gr_down_q8_sm70_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else gr_down_q8_fast_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
#endif
    } else gr_down_q8_kernel<T><<<dim3(Q8_RG + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if !STRATA_GR_FAST_BUILD
    if (m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {   // HIP (not gfx906): the block owns a q8_1 group
        static const int upg = [] { const char* v = std::getenv("STRATA_GR_Q32_G"); const int g = v ? std::atoi(v) : 1; return g == 2 || g == 4 || g == 8 ? g : 1; }();
        if (upg == 2) gr_up_q8_q32_kernel<T, 2><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 4) gr_up_q8_q32_kernel<T, 4><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 8) gr_up_q8_q32_kernel<T, 8><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else gr_up_q8_q32_kernel<T, 1><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        return;
    }
#endif
    if (ts) {
        if (up_cols != 0 && (up_cols == UPM_COLS || m.a[0].q8_mixed == nullptr)) {
            gr_mid_q8_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
            switch (up_cols) {
                case 16:
#if !defined(__HIPCC__)
                    if (up_mode == 2) gr_up_q8_split_v2_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
                    else gr_up_q8_split_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
#else
                    gr_up_q8_split_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
#endif
                    break;
                case 8:  gr_up_q8_split_kernel<T, 8><<<N / 8, THREADS, 0, st>>>(m); break;
                case 4:  gr_up_q8_split_kernel<T, 4><<<N / 4, THREADS, 0, st>>>(m); break;
                case 2:  gr_up_q8_split_kernel<T, 2><<<N / 2, THREADS, 0, st>>>(m); break;
                default: gr_up_q8_fast_kernel<T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); break;
            }
        } else {
            gr_up_q8_fast_kernel<T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        }
    } else gr_up_q8_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
}
void launch_q8(const GrMulti& m, float* scratch, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * Q8_NKC * PR;
    switch (m.T) {
        case 1: launch_q8_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_q8_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_q8_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_q8_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_q8_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_q8_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_q8_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_q8_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

