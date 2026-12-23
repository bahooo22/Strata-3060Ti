// q4s: part of the Q4S expert monolith: the public API implementations (monolith lines 1733-2237)
// q4s_api.cuh - part of the Q4S expert monolith: the public API implementations (monolith lines 1733-2237)

#pragma once


// -----------------------------------------------------------------------------
// Public API implementations
// -----------------------------------------------------------------------------

bool q4s_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int dev = (device >= 0) ? device : cur;
    const int slot = dev & (kMaxDevices - 1);
    if (g_dev[slot].e8p.load(std::memory_order_acquire) != nullptr &&
        g_dev[slot].trit.load(std::memory_order_acquire) != nullptr) {
        return true;
    }

    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_dev[slot].e8p.load(std::memory_order_relaxed) != nullptr &&
        g_dev[slot].trit.load(std::memory_order_relaxed) != nullptr) {
        return true;
    }

    if (dev != cur && cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    uint8_t e8p_host[2048];
    build_e8p_codebook(e8p_host);

    uint32_t trit_host[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>(((x % 3) - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        trit_host[2 * b] = lo;
        trit_host[2 * b + 1] = static_cast<uint32_t>(((x % 3) - 1) & 0xFF);
    }

    uint32_t* d_e8p = nullptr;
    uint32_t* d_trit = nullptr;
    bool ok = (cudaMalloc(reinterpret_cast<void**>(&d_e8p), 2048) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&d_trit), 2048) == cudaSuccess) &&
              (cudaMemcpy(d_e8p, e8p_host, 2048, cudaMemcpyHostToDevice) == cudaSuccess) &&
              (cudaMemcpy(d_trit, trit_host, 2048, cudaMemcpyHostToDevice) == cudaSuccess);

    if (ok) {
        int maj = 0, mnr = 0, max_sm = 49152;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && optin > max_sm) {
            max_sm = optin;
        } else {
            (void) cudaGetLastError();
            int base_sm = 0;
            if (cudaDeviceGetAttribute(&base_sm, cudaDevAttrMaxSharedMemoryPerBlock, dev) == cudaSuccess && base_sm > max_sm) {
                max_sm = base_sm;
            }
        }
#endif
        g_dev[slot].cc.store(maj * 10 + mnr, std::memory_order_relaxed);
        g_dev[slot].max_smem.store(max_sm, std::memory_order_relaxed);
        g_dev[slot].e8p.store(d_e8p, std::memory_order_release);
        g_dev[slot].trit.store(d_trit, std::memory_order_release);
    } else {
        cudaFree(d_e8p);
        cudaFree(d_trit);
        (void) cudaGetLastError();
    }

    if (dev != cur) cudaSetDevice(cur);
    return ok;
}

bool q4s_prefill_tc_available(int device) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // HIP: the gfx11 / gfx12 WMMA tile (q4s_expert_hip_wmma.inc); STRATA_Q4S_EXACT=1 or STRATA_Q4S_WMMA=0 keep the scalar tile
    if (q4s_force_exact_env() || q4s_hw_env_off()) return false;
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (!q4s_init(dev)) return false;
    return q4s_hw_arch_ok(dev);
#else
    if (q4s_force_exact_env()) return false;
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (!q4s_init(dev)) return false;
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    const int max_sm = g_dev[slot].max_smem.load(std::memory_order_acquire);
    // sm_70+ with at least 56 KiB dynamic SMEM (covers all codes 1..8 including S8_K = 52.8 KiB;
    // Volta sm_70 has 96 KiB, Turing sm_75 has 64 KiB, Ampere+ has >= 100 KiB).
    return cc >= 70 && max_sm >= static_cast<int>(tc_smem_bytes<8>(cc == 70 ? kVoltaCwBytes : 0));
#endif
}

size_t q4s_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) noexcept {
    const size_t gu = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(2 * n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    const size_t act = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    return gu + act;
}

void q4s_fwht128(const float* x, float* y, int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    const int n128 = M * (K / 128);
    k_q4s_fwht128<<<(n128 + 3) / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(x, y, n128);
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);
    (void) dev;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int gy = static_cast<int>((grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups);
    const int cap_g = static_cast<int>(cap_groups);

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_RTX30_CUDA)
    if (q4s_dp4a_decode_enabled(dev) && n_embd <= 2048 && n_ff <= 2048 &&
        (n_embd & 255) == 0 && (n_ff & 127) == 0) {
        const size_t dn_xs_off = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff)) + 255u) & ~size_t(255);
        // Stage 1: gu = W_gu . xr_f32 (zero-I2F dp4a, 2 rows/warp)
        {
            const dim3 grid((2 * n_ff + 7) / 8, gy);
            k_q4s_grouped_dp4a<false><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                xr_f32, 0, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
        // Stage 2: fused SwiGLU / S_xd -> FWHT-128 -> int8 + scale into act_scratch
        {
            const int nwarps = std::min(8, std::max(1, n_ff / 128));
            k_q4s_grouped_act_dp4a<<<gy, nwarps * 32, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, dn_xs_off, n_ff);
        }
        // Stage 3: out[ent_dst[e]] = W_dn . a_q8[e] (zero-I2F dp4a, 2 rows/warp)
        {
            const dim3 grid((n_embd + 7) / 8, gy);
            k_q4s_grouped_dp4a<true><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                act_scratch, dn_xs_off, out_f32, n_embd, n_ff, e8p, trit);
        }
        return;
    }
#endif

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // RDNA4 (gfx12) dedicated HIP-Graph-capturable TB=8 LDS sdot4 decode/verify path (strictly isolated from gfx11/gfx103x).
    if (!q4s_force_exact_env() && q4s_r97_sdot4_env_enabled() && q4s_hw_arch_mode(dev) == 3 &&
        n_embd <= 2048 && n_ff <= 2048 && (n_embd & 255) == 0 && (n_ff & 127) == 0) {
        const size_t dn_xs_off = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff)) + 255u) & ~size_t(255);
        {
            const dim3 grid((2 * n_ff + 7) / 8, gy);
            k_q4s_grouped_sdot4_r97<false><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                xr_f32, 0, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
        {
            const int nwarps = std::min(8, std::max(1, n_ff / 128));
            k_q4s_grouped_act_i8_r97<<<gy, nwarps * 32, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, dn_xs_off, n_ff);
        }
        {
            const dim3 grid((n_embd + 7) / 8, gy);
            k_q4s_grouped_sdot4_r97<true><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                act_scratch, dn_xs_off, out_f32, n_embd, n_ff, e8p, trit);
        }
        return;
    }
#endif

    // Stage 1: gu = W_gu . xr_f32
    {
        const dim3 grid((2 * n_ff + 3) / 4, gy);
        k_q4s_grouped_gemv<false><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
            xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
    }

    // Stage 2: a = FWHT128( (silu(gate) * up) / S_xd )
    {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
        k_q4s_grouped_act<<<gy, nwarps * 32, 0, s>>>(
            grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, n_ff);
    }

    // Stage 3: out[ent_dst[e]] = W_dn . a[e]
    {
        const dim3 grid((n_embd + 3) / 4, gy);
        k_q4s_grouped_gemv<true><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
            act_scratch, out_f32, n_embd, n_ff, e8p, trit);
    }
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, void* scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    const size_t gu_bytes = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(2 * n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    float* gu_scratch = static_cast<float*>(scratch);
    float* act_scratch = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + gu_bytes);
    q4s_expert_grouped(grp_ptr, grp_start, n_groups_dev, ent_dst, ent_tok, cap_groups, cap_entries,
                       xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream, grid_groups);
}

void q4s_prefill_prep_x(const float* xr_f32, int n_tok, int n_embd, void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (n_tok <= 0 || n_embd <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (!q4s_prefill_tc_available(dev)) return;
    const int hw_mode = q4s_hw_arch_mode(dev);
    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    std::lock_guard<std::mutex> lk(w.mu);
    const size_t elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (((hw_mode == 1 || hw_mode == 3) && q4s_hw_i8_enabled()) || (hw_mode == 2 && q4s_rdna2_sdot4_enabled())) {
        if (!w.ensure_i8_gu(elems)) return;
        k_q4s_hw_quant_i8<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xq_gu, w.xqs_gu);
        return;
    }
    if (!w.ensure_split_gu(elems)) return;
    if (hw_mode == 2) {
        k_q4s_rdna2_act_f16<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xh_gu, w.xs_gu);
    } else {
        k_q4s_hw_split_act<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xh_gu, w.xl_gu, w.xs_gu);
    }
#else
    if (n_tok <= 0 || n_embd <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (!q4s_prefill_tc_available(dev)) return;
    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    std::lock_guard<std::mutex> lk(w.mu);
    const size_t elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
#ifdef STRATA_RTX30_CUDA
#else  // not STRATA_RTX30_CUDA: the base text
    if (!w.ensure_split_gu(elems)) return;
#endif  // STRATA_RTX30_CUDA
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
#ifdef STRATA_RTX30_CUDA
    if (q4s_prefill_i8_tc_enabled(dev)) {
        if (!w.ensure_i8_gu(elems)) return;
        k_q4s_quant_act_i8<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            xr_f32, n_groups, w.xq_gu, w.xqs_gu);
        return;
    }
    if (!w.ensure_split_gu(elems)) return;
#endif  // STRATA_RTX30_CUDA
    k_q4s_split_act<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        xr_f32, n_groups, w.xh_gu, w.xl_gu, w.xs_gu);
#endif
}

void q4s_prefill_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* ent_dst, const int32_t* ent_tok,
                         int n_groups, int n_entries, int n_tok,
                         const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                         int n_embd, int n_ff, void* stream,
                         uint32_t gu_code_mask, uint32_t dn_code_mask,
                         bool prep_x, bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0) return;

    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);

    const int slot = dev & (kMaxDevices - 1);
    Q4sPrefillWork& w = g_pf_work[slot];
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    const int max_tiles_s = n_entries / kScalarTileN + n_groups + 1;
    std::lock_guard<std::mutex> lk(w.mu);
    if (!w.ensure_tiles(max_tiles_s, n_entries)) {
        // Ultra-low-VRAM emergency fallback: use decode grouped kernel (zero extra workspace)
        q4s_expert_grouped(grp_ptr, grp_start, nullptr, ent_dst, ent_tok,
                           n_groups, n_entries, xr_f32, gu_scratch, act_scratch, out_f32,
                           n_embd, n_ff, stream, n_groups);
        return;
    }

    const uint32_t kAllCodesMask = 0x1FEu;  // bits 1..8
    const uint32_t gm = (gu_code_mask & kAllCodesMask) ? (gu_code_mask & kAllCodesMask) : kAllCodesMask;
    const uint32_t dm = (dn_code_mask & kAllCodesMask) ? (dn_code_mask & kAllCodesMask) : kAllCodesMask;

    bool use_tc = false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    bool use_hmma_4p8c = false;
#endif
#ifdef STRATA_RTX30_CUDA
    bool use_i8_tc = false;
#endif  // STRATA_RTX30_CUDA
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    if (!force_exact && !q4s_force_exact_env() && n_entries >= 64 && q4s_hmma_4p8c_enabled(dev) &&
        (n_embd % hmma_grouped::kKS == 0) && (n_ff % hmma_grouped::kKS == 0)) {
        use_tc = true;
        use_hmma_4p8c = true;
    } else if (!force_exact && !q4s_force_exact_env() && n_entries >= 32 && q4s_prefill_tc_available(dev)) {
        const size_t gu_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
        const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
#ifdef STRATA_RTX30_CUDA
        if (cc >= 80 && q4s_prefill_i8_tc_enabled(dev) && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            use_i8_tc = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_quant_act_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (w.ensure_split_gu(gu_elems) && w.ensure_split_dn(dn_elems)) {
#else  // not STRATA_RTX30_CUDA: the base text
        if (w.ensure_split_gu(gu_elems) && w.ensure_split_dn(dn_elems)) {
#endif  // STRATA_RTX30_CUDA
            use_tc = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xh_gu, w.xl_gu, w.xs_gu);
            }
        }
    }
#else
    // HIP: gfx12 (RDNA4, mode 3) dedicated 128x64 INT8 WMMA; gfx11 (RDNA3/3.5, mode 1) 64x64/64x32 INT8 WMMA;
    //      gfx1030/1031/1032 (RDNA2, mode 2) INT8 sdot4 (or fdot2 if STRATA_Q4S_RDNA2_SDOT4=0).
    int hip_hw_mode = 0;
    bool hip_use_i8 = false;
    bool hip_use_r2_sdot4 = false;
    if (!force_exact && n_entries >= 32 && q4s_prefill_tc_available(dev)) {
        hip_hw_mode = q4s_hw_arch_mode(dev);
        const size_t gu_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
        const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
        if ((hip_hw_mode == 1 || hip_hw_mode == 3) && q4s_hw_i8_enabled() && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            hip_use_i8 = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_hw_quant_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (hip_hw_mode == 2 && q4s_rdna2_sdot4_enabled() && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            hip_use_r2_sdot4 = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                k_q4s_hw_quant_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (w.ensure_split_gu(gu_elems) && w.ensure_split_dn(dn_elems)) {
            use_tc = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                if (hip_hw_mode == 2) {
                    k_q4s_rdna2_act_f16<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                        xr_f32, ng, w.xh_gu, w.xs_gu);
                } else {
                    k_q4s_hw_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                        xr_f32, ng, w.xh_gu, w.xl_gu, w.xs_gu);
                }
            }
        }
    }
#ifdef STRATA_RTX30_CUDA
    (void) use_i8_tc;
#endif  // STRATA_RTX30_CUDA
#endif

    // ---------------- Stage 1: Gate/Up ----------------
    if (!use_tc) {
        k_q4s_build_tiles<<<1, 256, 0, s>>>(
            grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/0,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
        const dim3 grid((2 * n_ff + 3) / 4, max_tiles_s);
        k_q4s_scalar_tile<false><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
    } else {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (use_hmma_4p8c) {
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/3,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
            const int max_tiles_hmma = n_entries / hmma_grouped::kMCap + n_groups + 1;
            if (gm & (1u << 1)) launch_hmma_4p8c_code<1, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 2)) launch_hmma_4p8c_code<2, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 3)) launch_hmma_4p8c_code<3, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 4)) launch_hmma_4p8c_code<4, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 5)) launch_hmma_4p8c_code<5, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 6)) launch_hmma_4p8c_code<6, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 7)) launch_hmma_4p8c_code<7, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 8)) launch_hmma_4p8c_code<8, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
        } else {
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/2,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
            const int max_tiles_tc = n_entries / kTcN + n_groups + 1;
#ifdef STRATA_RTX30_CUDA
            if (use_i8_tc) {
                if (gm & (1u << 1)) launch_tc_i8_code<1, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 2)) launch_tc_i8_code<2, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 3)) launch_tc_i8_code<3, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 4)) launch_tc_i8_code<4, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 5)) launch_tc_i8_code<5, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 6)) launch_tc_i8_code<6, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 7)) launch_tc_i8_code<7, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 8)) launch_tc_i8_code<8, false>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            } else {
                if (gm & (1u << 1)) launch_tc_code<1, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 2)) launch_tc_code<2, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 3)) launch_tc_code<3, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 4)) launch_tc_code<4, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 5)) launch_tc_code<5, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 6)) launch_tc_code<6, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 7)) launch_tc_code<7, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
                if (gm & (1u << 8)) launch_tc_code<8, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            }
#else  // not STRATA_RTX30_CUDA: the base text
            if (gm & (1u << 1)) launch_tc_code<1, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 2)) launch_tc_code<2, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 3)) launch_tc_code<3, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 4)) launch_tc_code<4, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 5)) launch_tc_code<5, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 6)) launch_tc_code<6, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 7)) launch_tc_code<7, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            if (gm & (1u << 8)) launch_tc_code<8, false>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
#endif  // STRATA_RTX30_CUDA
        }
#else
        const int hip_tn = (hip_use_i8 && n_entries >= (hip_hw_mode == 3 ? 512 : 2048)) ? 64 : kTcN;
        k_q4s_build_tiles<<<1, 256, 0, s>>>(
            grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/1,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp, hip_tn);
        const int max_tiles_tc = n_entries / hip_tn + n_groups + 1;
        if (hip_use_i8 && hip_hw_mode == 3) {
#define Q4S_HWI8_R97_GU(CC) \
            if (gm & (1u << CC)) launch_hw_i8_r97_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HWI8_R97_GU(1) Q4S_HWI8_R97_GU(3) Q4S_HWI8_R97_GU(4) Q4S_HWI8_R97_GU(5) Q4S_HWI8_R97_GU(6) Q4S_HWI8_R97_GU(7) Q4S_HWI8_R97_GU(8)
#undef Q4S_HWI8_R97_GU
        } else if (hip_use_i8) {
#define Q4S_HWI8_GU(CC) \
            if (gm & (1u << CC)) launch_hw_i8_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HWI8_GU(1) Q4S_HWI8_GU(3) Q4S_HWI8_GU(4) Q4S_HWI8_GU(5) Q4S_HWI8_GU(6) Q4S_HWI8_GU(7) Q4S_HWI8_GU(8)
#undef Q4S_HWI8_GU
        } else if (hip_use_r2_sdot4) {
#define Q4S_R2I8_GU(CC) \
            if (gm & (1u << CC)) launch_rdna2_sdot4_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_R2I8_GU(1) Q4S_R2I8_GU(3) Q4S_R2I8_GU(4) Q4S_R2I8_GU(5) Q4S_R2I8_GU(6) Q4S_R2I8_GU(7) Q4S_R2I8_GU(8)
#undef Q4S_R2I8_GU
        } else if (hip_hw_mode == 2) {
#define Q4S_R2_GU(CC) \
            if (gm & (1u << CC)) launch_rdna2_fdot2_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_R2_GU(1) Q4S_R2_GU(3) Q4S_R2_GU(4) Q4S_R2_GU(5) Q4S_R2_GU(6) Q4S_R2_GU(7) Q4S_R2_GU(8)
#undef Q4S_R2_GU
        } else {
#define Q4S_HW_GU(CC) \
            if (gm & (1u << CC)) launch_hw_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HW_GU(1) Q4S_HW_GU(3) Q4S_HW_GU(4) Q4S_HW_GU(5) Q4S_HW_GU(6) Q4S_HW_GU(7) Q4S_HW_GU(8)
#undef Q4S_HW_GU
        }
        if (gm & (1u << 2)) {
            const dim3 grid((2 * n_ff + 3) / 4, max_tiles_s);
            k_q4s_scalar_tile<false><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, w.tile_g + 2 * max_tiles_s, w.tile_j + 2 * max_tiles_s, w.code_ntiles + 2,
                ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
#endif
    }

    // ---------------- Stage 2: SwiGLU / S_xd + FWHT-128 (+ fused INT8 quant on HIP when code 2 absent) ----------------
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    const bool hip_fused_act_i8 = use_tc && (hip_use_i8 || hip_use_r2_sdot4) && ((dm & (1u << 2)) == 0);
    if (hip_fused_act_i8) {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
        k_q4s_prefill_act_i8<<<n_entries, nwarps * 32, 0, s>>>(
            grp_ptr, w.ent_grp, n_entries, gu_scratch, w.xq_dn, w.xqs_dn, n_ff);
    } else
#endif
    {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
        k_q4s_prefill_act<<<n_entries, nwarps * 32, 0, s>>>(
            grp_ptr, w.ent_grp, n_entries, gu_scratch, act_scratch, n_ff);
    }

    // ---------------- Stage 3: Down ----------------
    if (!use_tc) {
        const dim3 grid((n_embd + 3) / 4, max_tiles_s);
        k_q4s_scalar_tile<true><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit);
    } else {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (use_hmma_4p8c) {
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/1, /*by_code=*/3,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, nullptr);
            const int max_tiles_hmma = n_entries / hmma_grouped::kMCap + n_groups + 1;
            if (dm & (1u << 1)) launch_hmma_4p8c_code<1, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 2)) launch_hmma_4p8c_code<2, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 3)) launch_hmma_4p8c_code<3, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 4)) launch_hmma_4p8c_code<4, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 5)) launch_hmma_4p8c_code<5, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 6)) launch_hmma_4p8c_code<6, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 7)) launch_hmma_4p8c_code<7, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 8)) launch_hmma_4p8c_code<8, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_hmma, ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit, s);
        } else {
            const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
            const size_t ng = dn_elems / 64;
#ifdef STRATA_RTX30_CUDA
            if (use_i8_tc) {
                k_q4s_quant_act_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xq_dn, w.xqs_dn);
            } else {
                k_q4s_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xh_dn, w.xl_dn, w.xs_dn);
            }
#else  // not STRATA_RTX30_CUDA: the base text
            k_q4s_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                act_scratch, ng, w.xh_dn, w.xl_dn, w.xs_dn);
#endif  // STRATA_RTX30_CUDA
            k_q4s_build_tiles<<<1, 256, 0, s>>>(
                grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/1, /*by_code=*/2,
                max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, nullptr);
            const int max_tiles_tc = n_entries / kTcN + n_groups + 1;
#ifdef STRATA_RTX30_CUDA
            if (use_i8_tc) {
                if (dm & (1u << 1)) launch_tc_i8_code<1, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 2)) launch_tc_i8_code<2, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 3)) launch_tc_i8_code<3, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 4)) launch_tc_i8_code<4, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 5)) launch_tc_i8_code<5, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 6)) launch_tc_i8_code<6, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 7)) launch_tc_i8_code<7, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 8)) launch_tc_i8_code<8, true>(w, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            } else {
                if (dm & (1u << 1)) launch_tc_code<1, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 2)) launch_tc_code<2, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 3)) launch_tc_code<3, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 4)) launch_tc_code<4, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 5)) launch_tc_code<5, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 6)) launch_tc_code<6, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 7)) launch_tc_code<7, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
                if (dm & (1u << 8)) launch_tc_code<8, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            }
#else  // not STRATA_RTX30_CUDA: the base text
            if (dm & (1u << 1)) launch_tc_code<1, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 2)) launch_tc_code<2, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 3)) launch_tc_code<3, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 4)) launch_tc_code<4, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 5)) launch_tc_code<5, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 6)) launch_tc_code<6, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 7)) launch_tc_code<7, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            if (dm & (1u << 8)) launch_tc_code<8, true>(w, cc, grp_ptr, grp_start, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
#endif  // STRATA_RTX30_CUDA
        }
#else
        if (!hip_fused_act_i8) {
            const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
            const size_t ng = dn_elems / 64;
            if (hip_use_i8 || hip_use_r2_sdot4) {
                k_q4s_hw_quant_i8<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xq_dn, w.xqs_dn);
            } else if (hip_hw_mode == 2) {
                k_q4s_rdna2_act_f16<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xh_dn, w.xs_dn);
            } else {
                k_q4s_hw_split_act<<<static_cast<unsigned>((ng + 7) / 8), 256, 0, s>>>(
                    act_scratch, ng, w.xh_dn, w.xl_dn, w.xs_dn);
            }
        }
        const int hip_tn = (hip_use_i8 && n_entries >= (hip_hw_mode == 3 ? 512 : 2048)) ? 64 : kTcN;
        k_q4s_build_tiles<<<1, 256, 0, s>>>(
            grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/1, /*by_code=*/1,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, nullptr, hip_tn);
        const int max_tiles_tc = n_entries / hip_tn + n_groups + 1;
        if (hip_use_i8 && hip_hw_mode == 3) {
#define Q4S_HWI8_R97_DN(CC) \
            if (dm & (1u << CC)) launch_hw_i8_r97_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HWI8_R97_DN(1) Q4S_HWI8_R97_DN(3) Q4S_HWI8_R97_DN(4) Q4S_HWI8_R97_DN(5) Q4S_HWI8_R97_DN(6) Q4S_HWI8_R97_DN(7) Q4S_HWI8_R97_DN(8)
#undef Q4S_HWI8_R97_DN
        } else if (hip_use_i8) {
#define Q4S_HWI8_DN(CC) \
            if (dm & (1u << CC)) launch_hw_i8_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HWI8_DN(1) Q4S_HWI8_DN(3) Q4S_HWI8_DN(4) Q4S_HWI8_DN(5) Q4S_HWI8_DN(6) Q4S_HWI8_DN(7) Q4S_HWI8_DN(8)
#undef Q4S_HWI8_DN
        } else if (hip_use_r2_sdot4) {
#define Q4S_R2I8_DN(CC) \
            if (dm & (1u << CC)) launch_rdna2_sdot4_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_R2I8_DN(1) Q4S_R2I8_DN(3) Q4S_R2I8_DN(4) Q4S_R2I8_DN(5) Q4S_R2I8_DN(6) Q4S_R2I8_DN(7) Q4S_R2I8_DN(8)
#undef Q4S_R2I8_DN
        } else if (hip_hw_mode == 2) {
#define Q4S_R2_DN(CC) \
            if (dm & (1u << CC)) launch_rdna2_fdot2_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_R2_DN(1) Q4S_R2_DN(3) Q4S_R2_DN(4) Q4S_R2_DN(5) Q4S_R2_DN(6) Q4S_R2_DN(7) Q4S_R2_DN(8)
#undef Q4S_R2_DN
        } else {
#define Q4S_HW_DN(CC) \
            if (dm & (1u << CC)) launch_hw_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HW_DN(1) Q4S_HW_DN(3) Q4S_HW_DN(4) Q4S_HW_DN(5) Q4S_HW_DN(6) Q4S_HW_DN(7) Q4S_HW_DN(8)
#undef Q4S_HW_DN
        }
        if (dm & (1u << 2)) {
            const dim3 grid((n_embd + 3) / 4, max_tiles_s);
            k_q4s_scalar_tile<true><<<grid, 128, 0, s>>>(
                grp_ptr, grp_start, w.tile_g + 2 * max_tiles_s, w.tile_j + 2 * max_tiles_s, w.code_ntiles + 2,
                ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit);
        }
#endif
    }
}

void q4s_prefill_grouped_host(const uint64_t* host_grp_ptr, const int32_t* host_grp_start,
                              const int32_t* ent_dst, const int32_t* ent_tok,
                              int n_groups, int n_entries, int n_tok,
                              const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                              int n_embd, int n_ff, void* stream,
                              uint32_t gu_code_mask, uint32_t dn_code_mask,
                              bool prep_x, bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0) return;

    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);

    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    // Pack [grp_ptr (n_groups * u64) | grp_start ((n_groups + 1) * i32)] into u32 words.
    const size_t ptr_words = static_cast<size_t>(n_groups) * 2;
    const size_t start_words = static_cast<size_t>(n_groups) + 1;
    const size_t total_words = ptr_words + start_words;

    unsigned long long* d_ptr = nullptr;
    int32_t* d_start = nullptr;
    {
        std::lock_guard<std::mutex> lk(w.mu);
        if (!w.ensure_rec(total_words)) return;
        d_ptr = reinterpret_cast<unsigned long long*>(w.d_rec);
        d_start = reinterpret_cast<int32_t*>(w.d_rec + ptr_words);
        if (w.ring_mapped_ok) {
            const int ri = w.ring_pos;
            w.ring_pos = (w.ring_pos + 1) & (Q4sPrefillWork::kRingSlots - 1);
            if (w.ev_live[ri]) {
                cudaEventSynchronize(w.ev_ring[ri]);
                w.ev_live[ri] = false;
            }
            std::memcpy(w.h_ring[ri], host_grp_ptr, static_cast<size_t>(n_groups) * sizeof(uint64_t));
            std::memcpy(w.h_ring[ri] + ptr_words, host_grp_start, start_words * sizeof(int32_t));
            k_q4s_copy_u32<<<1, 128, 0, s>>>(w.d_rec, w.m_ring[ri], static_cast<int>(total_words));
            cudaEventRecord(w.ev_ring[ri], s);
            w.ev_live[ri] = true;
        } else {
            cudaMemcpyAsync(d_ptr, host_grp_ptr, static_cast<size_t>(n_groups) * sizeof(uint64_t), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_start, host_grp_start, start_words * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        }
    }

    q4s_prefill_grouped(d_ptr, d_start, ent_dst, ent_tok, n_groups, n_entries, n_tok,
                        xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream,
                        gu_code_mask, dn_code_mask, prep_x, force_exact);
}

