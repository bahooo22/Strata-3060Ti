// ncx: ncx_main_expert_tier.cuh - part 05 of the ncx_main split. expert tier tables and hot-pool bookkeeping
    h_tab_meta = tab;
    if (tier.full) {
#if defined(STRATA_USE_HIP)
        if (pack.is_gguf) {
            planned_bytes = used_now + n4;
            // Hardware A/B (Strix Halo 107.9 GiB Win UMA): compressed native IQ* (27.86 GiB) is faster on 256 GB/s UMA
            // AND avoids WDDM's single-allocation ceiling (~36-40 GiB); keep expert R4 opt-in via NCX_HIP_R4=2 with safe fallback.
            static const int r4_env = std::getenv("NCX_HIP_R4") ? std::atoi(std::getenv("NCX_HIP_R4")) : 0;
            const bool want_exp_r4 = (r4_env >= 2);
            const size_t r4_guard = (3ull << 30);
            const size_t r4_headroom = (want_exp_r4 && avail > n4 + r4_guard) ? (avail - n4 - r4_guard) : 0;
            const int n_moe = (int)pack.moe_ids.size();
            std::vector<uint8_t> r4_w1(n_moe, 0), r4_w2(n_moe, 0);
            size_t r4_extra_bytes = 0;
            int r4_sides_cnt = 0;
            if (r4_headroom > 0) {
                auto prio = [](int c) -> int {
                    switch (c) {
                        case ncx::C_IQ1_S:   return 650;
                        case ncx::C_IQ1_M:   return 600;
                        case ncx::C_IQ2_XXS: return 500;
                        case ncx::C_IQ2_XS:  return 450;
                        case ncx::C_IQ2_S:   return 400;
                        case ncx::C_IQ3_XXS: return 350;
                        case ncx::C_IQ3_S:   return 300;
                        default: return 0;
                    }
                };
                struct Cand { int ms; int side; int p; size_t delta; uint8_t r4c; };
                std::vector<Cand> cands;
                constexpr uint32_t R4_SLAB_BYTES = (uint32_t)((4096ull * 768ull / 256ull) * 144ull);  // 1,769,472 B (64B aligned)
                for (int ms = 0; ms < n_moe; ++ms) {
                    const auto& x0 = pack.experts[(size_t)ms * NEXP];
                    const int r1 = ncx::hip_r4_code_for_iq(x0.c1);
                    const int r2 = ncx::hip_r4_code_for_iq(x0.c2);
                    if (r1 && R4_SLAB_BYTES > x0.w1_raw_bytes)
                        cands.push_back({ms, 0, prio(x0.c1), (size_t)(R4_SLAB_BYTES - x0.w1_raw_bytes) * NEXP, (uint8_t)r1});
                    if (r2 && R4_SLAB_BYTES > x0.w2_raw_bytes)
                        cands.push_back({ms, 1, prio(x0.c2), (size_t)(R4_SLAB_BYTES - x0.w2_raw_bytes) * NEXP, (uint8_t)r2});
                }
                std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
                for (const auto& cd : cands) {
                    if (r4_extra_bytes + cd.delta <= r4_headroom) {
                        if (cd.side == 0) r4_w1[cd.ms] = cd.r4c;
                        else r4_w2[cd.ms] = cd.r4c;
                        r4_extra_bytes += cd.delta;
                        ++r4_sides_cnt;
                    }
                }
            }
            constexpr uint32_t R4_MAT_BYTES = (uint32_t)((4096ull * 768ull / 256ull) * 144ull);
            std::vector<uint64_t> dst_off(total_experts, 0);
            uint64_t total_alloc = 0;
            for (size_t i = 0; i < total_experts; ++i) {
                const int ms = (int)(i / NEXP);
                const auto& x = pack.experts[i];
                const uint32_t w1b = r4_w1[ms] ? R4_MAT_BYTES : ((x.w1_raw_bytes + 63u) & ~63u);
                const uint32_t w2b = r4_w2[ms] ? R4_MAT_BYTES : ((x.w2_raw_bytes + 63u) & ~63u);
                dst_off[i] = total_alloc;
                tab[i].w2off = w1b;
                tab[i].c1 = r4_w1[ms] ? r4_w1[ms] : x.c1;
                tab[i].c2 = r4_w2[ms] ? r4_w2[ms] : x.c2;
                total_alloc += (uint64_t)w1b + (uint64_t)w2b;
            }
            h_tab_meta = tab;
            planned_bytes = used_now + total_alloc;
            if (r4_sides_cnt > 0) {
                uint8_t* p_try = nullptr;
                if (cudaMalloc(&p_try, (size_t)total_alloc) == cudaSuccess) {
                    d_sec4 = p_try;
                    bytes_experts += (size_t)total_alloc;
                } else {
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "[ncx] hip-r4: %.2f GiB single allocation rejected by driver; falling back to native IQ* (%.2f GiB)\n",
                                 total_alloc / 1073741824.0, n4 / 1073741824.0);
                    std::fill(r4_w1.begin(), r4_w1.end(), 0);
                    std::fill(r4_w2.begin(), r4_w2.end(), 0);
                    r4_sides_cnt = 0;
                    total_alloc = 0;
                    for (size_t i = 0; i < total_experts; ++i) {
                        const auto& x = pack.experts[i];
                        const uint32_t w1b = (x.w1_raw_bytes + 63u) & ~63u;
                        const uint32_t w2b = (x.w2_raw_bytes + 63u) & ~63u;
                        dst_off[i] = total_alloc;
                        tab[i].w2off = w1b;
                        tab[i].c1 = x.c1;
                        tab[i].c2 = x.c2;
                        total_alloc += (uint64_t)w1b + (uint64_t)w2b;
                    }
                    h_tab_meta = tab;
                    planned_bytes = used_now + total_alloc;
                    d_sec4 = dalloc<uint8_t>((size_t)total_alloc, &bytes_experts);
                }
            } else {
                d_sec4 = dalloc<uint8_t>((size_t)total_alloc, &bytes_experts);
            }
            // P24 (HIP): Surplus-VRAM per-layer split column-ordered W2 zero-skip (RDNA4 / RDNA3.5 / RDNA3).
            // Never allocates a monolithic slab (>1 GiB) and never evicts a single expert; respects WDDM / AMDGPU ttm.pages_limit.
            const char* col_env_s = std::getenv("NCX_W2_COLSKIP");
            const bool col_default_arch = (arch.cls == ncx::ArchClass::RDNA4 ||
                                           arch.cls == ncx::ArchClass::RDNA35 ||
                                           arch.cls == ncx::ArchClass::RDNA3);
            const bool want_colw2 = col_env_s ? (std::atoi(col_env_s) != 0) : col_default_arch;
            int col_layers_ok = 0;
            std::vector<size_t> col_exp_bytes((size_t)n_moe, 0);
            hip_colw2_layer_on.assign((size_t)n_moe, 0);
            d_hip_colw2_layers.assign((size_t)n_moe, nullptr);
            if (want_colw2 && r4_sides_cnt == 0) {
                size_t fb_now = 0, tb_now = 0;
                ncx_mem_info(&fb_now, &tb_now);
                const size_t col_guard = arch.integrated ? (3ull << 30) : (1536ull << 20);
                const size_t avail_left = (avail > total_alloc + col_guard) ? (avail - total_alloc - col_guard) : 0;
                const size_t fb_left = (fb_now > col_guard + post_alloc_reserve) ? (fb_now - col_guard - post_alloc_reserve) : 0;
                size_t col_budget = std::min(avail_left, fb_left);
                int max_col_layers = n_moe;
                if (const char* lim = std::getenv("NCX_W2_COLSKIP_LAYERS")) {
                    const int v = std::atoi(lim);
                    if (v >= 0) max_col_layers = std::min(max_col_layers, v);
                }
                std::vector<int> layer_ord((size_t)n_moe);
                std::iota(layer_ord.begin(), layer_ord.end(), 0);
                std::stable_sort(layer_ord.begin(), layer_ord.end(), [&](int a, int b) {
                    const float wa = layer_slot_weight(a), wb = layer_slot_weight(b);
                    return (wa != wb) ? (wa > wb) : (a < b);
                });
                size_t col_used = 0;
                for (int ms : layer_ord) {
                    if (col_layers_ok >= max_col_layers) break;
                    const int c2 = pack.experts[(size_t)ms * NEXP].c2;
                    const size_t eb = ncx::hip_colw2_expert_bytes(c2);
                    if (eb == 0) continue;
                    bool same = true;
                    for (int e = 1; e < NEXP; ++e) {
                        if (pack.experts[(size_t)ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                    }
                    if (!same) continue;
                    const size_t lb = eb * (size_t)NEXP;
                    if (col_used + lb > col_budget) continue;
                    uint8_t* pl = nullptr;
                    if (cudaMalloc(&pl, lb) != cudaSuccess) {
                        (void)cudaGetLastError();
                        break;
                    }
                    d_hip_colw2_layers[(size_t)ms] = pl;
                    hip_colw2_layer_on[(size_t)ms] = 1;
                    col_exp_bytes[(size_t)ms] = eb;
                    col_used += lb;
                    ++col_layers_ok;
                }
                if (col_layers_ok > 0) {
                    hip_colw2_bytes = col_used;
                    bytes_experts += col_used;
                    planned_bytes += col_used;
                }
            }
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<size_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    uint8_t* d_tmp = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, (size_t)max_slab));
                    if (r4_sides_cnt > 0) CK(cudaMalloc(&d_tmp, (size_t)max_slab));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const size_t i = next.fetch_add(1);
                        if (i >= total_experts) break;
                        const int ms = (int)(i / NEXP);
                        const int ex = (int)(i % NEXP);
                        const auto& x = pack.experts[i];
                        if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "gguf expert read failed\n"); std::exit(8); }
                        uint8_t* dst = d_sec4 + dst_off[i];
                        if (r4_w1[ms]) {
                            CK(cudaMemcpyAsync(d_tmp, hb, x.w1_raw_bytes, cudaMemcpyHostToDevice, s2));
                            ncx::launch_repack_iq_to_r4_hip(x.c1, d_tmp, dst, (4096LL * 768LL) >> 8, s2);
                        } else {
                            CK(cudaMemcpyAsync(dst, hb, x.w1_raw_bytes, cudaMemcpyHostToDevice, s2));
                        }
                        if (r4_w2[ms]) {
                            CK(cudaMemcpyAsync(d_tmp + x.w2off, hb + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, s2));
                            ncx::launch_repack_iq_to_r4_hip(x.c2, d_tmp + x.w2off, dst + tab[i].w2off, (768LL * 4096LL) >> 8, s2);
                        } else {
                            CK(cudaMemcpyAsync(dst + tab[i].w2off, hb + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, s2));
                            if (hip_colw2_layer_on[(size_t)ms] && d_hip_colw2_layers[(size_t)ms]) {
                                ncx::launch_repack_iq_to_colw2_hip(
                                    x.c2, dst + tab[i].w2off,
                                    d_hip_colw2_layers[(size_t)ms] + (size_t)ex * col_exp_bytes[(size_t)ms], s2);
                            }
                        }
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    if (d_tmp) CK(cudaFree(d_tmp));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + dst_off[i];
            d_exp = dalloc<ncx::ExpDesc>(tab.size());
            CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            if (col_layers_ok > 0) {
                std::vector<const uint8_t*> h_col_ptrs(total_experts, nullptr);
                for (int ms = 0; ms < n_moe; ++ms) {
                    if (!hip_colw2_layer_on[(size_t)ms]) continue;
                    for (int ex = 0; ex < NEXP; ++ex)
                        h_col_ptrs[(size_t)ms * NEXP + (size_t)ex] =
                            d_hip_colw2_layers[(size_t)ms] + (size_t)ex * col_exp_bytes[(size_t)ms];
                }
                d_hip_colw2_ptrs = dalloc<const uint8_t*>(total_experts);
                CK(cudaMemcpy(d_hip_colw2_ptrs, h_col_ptrs.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                hip_colw2_on = true;
                std::fprintf(stderr, "[ncx] hip-colw2: %d/%d MoE layers (split per-layer, +%.2f GiB VRAM) enabled (P24 zero-skip)\n",
                             col_layers_ok, n_moe, hip_colw2_bytes / 1073741824.0);
            }
            if (r4_sides_cnt > 0)
                std::fprintf(stderr, "[ncx] experts: FULL + HIP lossless R4 repack (%d/%d MoE sides, +%.2f GiB) = %.2f GiB in VRAM, %.1fs\n",
                             r4_sides_cnt, n_moe * 2, r4_extra_bytes / 1073741824.0, bytes_experts / 1073741824.0, now_s() - t0);
            else
                std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
            return;
        }
#else
        if (pack.is_gguf) {
            static const bool r4_exp_env = !std::getenv("NCX_R4_EXPERTS") || std::atoi(std::getenv("NCX_R4_EXPERTS")) != 0;
            // Blackwell sm_120a Wave-2 IQ routed experts + Task 19 (P24) surplus-VRAM column-ordered W2 zero-skip.
            // Live RTX PRO 6000 Blackwell A/B proved sm120a + Task 19 W2 zero-skip beats 100% R4 (+3.0%),
            // whereas sm120a WITHOUT zero-skip loses to BF16-native nc_kernels (-5.8% IQ3_S, -11.8% IQ2_XXS);
            // therefore OOTB engages sm120a strictly when surplus VRAM fits Task 19 W2 zero-skip (override: NCX_SM120_IQ=1|0).
            const char* sm120_env_s = std::getenv("NCX_SM120_IQ");
            const bool sm120_forced = sm120_env_s && std::atoi(sm120_env_s) != 0;
            const bool sm120_disabled = sm120_env_s && std::atoi(sm120_env_s) == 0;
            static const int zs_env = std::getenv("NCX_W2_COLSKIP") ? std::atoi(std::getenv("NCX_W2_COLSKIP")) : 1;
            const size_t n_moe_l_chk = pack.moe_ids.size();
            std::vector<uint8_t> v3_l_ok(n_moe_l_chk, 0);
            int v3_n_ok = 0;
            bool v3_ready = false;
            if (!sm120_disabled && sm120_v3_routed_on && n_moe_l_chk > 0) {
                for (size_t ms = 0; ms < n_moe_l_chk; ++ms) {
                    const int c1 = pack.experts[ms * NEXP].c1;
                    const int c2 = pack.experts[ms * NEXP].c2;
                    if (!ncx::sm120::v3_supports_iq_code(c1) || !ncx::sm120::v3_supports_iq_code(c2)) continue;
                    bool same = true;
                    for (int e = 1; e < NEXP; ++e) {
                        if (pack.experts[ms * NEXP + (size_t)e].c1 != c1 ||
                            pack.experts[ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                    }
                    if (same) {
                        v3_l_ok[ms] = 1;
                        ++v3_n_ok;
                    }
                }
                v3_ready = (v3_n_ok > 0);
            }
            std::vector<uint8_t> sm120_l_ok(n_moe_l_chk, 0);
            int sm120_n_ok = 0;
            uint64_t zs_est_bytes = 0;
            int zs_est_layers = 0;
            bool sm120_ready = false;
            if (!v3_ready && !sm120_disabled && arch.sm >= 120 && n_moe_l_chk > 0 && ncx::sm120::init(0)) {
                for (size_t ms = 0; ms < n_moe_l_chk; ++ms) {
                    const int c1 = pack.experts[ms * NEXP].c1;
                    const int c2 = pack.experts[ms * NEXP].c2;
                    if (!ncx::sm120::supports_iq_code(c1) || !ncx::sm120::supports_iq_code(c2)) continue;
                    bool same = true;
                    for (int e = 1; e < NEXP; ++e) {
                        if (pack.experts[ms * NEXP + (size_t)e].c1 != c1 ||
                            pack.experts[ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                    }
                    if (same) {
                        sm120_l_ok[ms] = 1;
                        ++sm120_n_ok;
                        if (zs_env != 0) {
                            const size_t sb = ncx::sm120::zeroskip_w2_bytes(c2);
                            if (sb > 0) { zs_est_bytes += (uint64_t)sb * (uint64_t)NEXP; ++zs_est_layers; }
                        }
                    }
                }
                const bool zs_fits = (zs_env != 0 && zs_est_layers > 0 && n4 + zs_est_bytes + (4ull << 30) <= avail);
                sm120_ready = (sm120_n_ok > 0) && (sm120_forced || zs_fits);
            }
            constexpr uint64_t R4_MAT_BYTES = (uint64_t)(IDIM * LAT / 256) * 144ull;  // 12288 * 144 = 1,769,472 B
            uint64_t r4_total = 0;
            bool any_r4 = false;
            std::vector<uint64_t> r4_off(total_experts, 0);
            std::vector<uint32_t> r4_w2off(total_experts, 0);
            for (size_t i = 0; i < total_experts; ++i) {
                const auto& x = pack.experts[i];
                const uint8_t rc1 = ncx::r4_code_for(x.c1), rc2 = ncx::r4_code_for(x.c2);
                if (rc1 || rc2) any_r4 = true;
                const uint32_t b1 = rc1 ? (uint32_t)R4_MAT_BYTES : x.w2off;
                const uint32_t b2 = rc2 ? (uint32_t)R4_MAT_BYTES : (x.bytes - x.w2off);
                r4_off[i] = r4_total;
                r4_w2off[i] = b1;
                r4_total += (uint64_t)b1 + (uint64_t)b2;
            }
            // Prefer sm120a Wave-3 xl ActQ16 (0 extra VRAM) or Wave-2 + Task 19 zero-skip when all layers are capable.
            const bool v3_all_layers = v3_ready && ((size_t)v3_n_ok == n_moe_l_chk);
            const bool sm120_all_layers = sm120_ready && ((size_t)sm120_n_ok == n_moe_l_chk);
            const bool full_r4 = !v3_all_layers && !sm120_all_layers && r4_exp_env && any_r4 && (r4_total + (2ull << 30) <= avail);
            if (full_r4) {
                planned_bytes = used_now + r4_total;
                d_sec4 = dalloc<uint8_t>((size_t)r4_total, &bytes_experts);
                const int NT = 4;
                std::vector<std::thread> th;
                std::atomic<size_t> next{0};
                for (int t = 0; t < NT; ++t)
                    th.emplace_back([&]() {
                        CK(cudaSetDevice(0));
                        uint8_t* hb = nullptr;
                        uint8_t* d_tmp = nullptr;
                        cudaStream_t s2;
                        CK(cudaMallocHost(&hb, (size_t)max_slab));
                        CK(cudaMalloc(&d_tmp, (size_t)max_slab));
                        CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                        while (true) {
                            const size_t i = next.fetch_add(1);
                            if (i >= total_experts) break;
                            const auto& x = pack.experts[i];
                            if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "gguf expert read failed\n"); std::exit(8); }
                            CK(cudaMemcpyAsync(d_tmp, hb, x.bytes, cudaMemcpyHostToDevice, s2));
                            uint8_t* dst = d_sec4 + r4_off[i];
                            const uint8_t rc1 = ncx::r4_code_for(x.c1), rc2 = ncx::r4_code_for(x.c2);
                            if (rc1) ncx::launch_repack_iq_to_r4(x.c1, d_tmp, dst, (size_t)(IDIM * LAT / 256), s2);
                            else CK(cudaMemcpyAsync(dst, d_tmp, x.w2off, cudaMemcpyDeviceToDevice, s2));
                            if (rc2) ncx::launch_repack_iq_to_r4(x.c2, d_tmp + x.w2off, dst + r4_w2off[i], (size_t)(IDIM * LAT / 256), s2);
                            else CK(cudaMemcpyAsync(dst + r4_w2off[i], d_tmp + x.w2off, x.bytes - x.w2off, cudaMemcpyDeviceToDevice, s2));
                            CK(cudaStreamSynchronize(s2));
                        }
                        CK(cudaStreamDestroy(s2));
                        CK(cudaFree(d_tmp));
                        CK(cudaFreeHost(hb));
                    });
                for (auto& x : th) x.join();
                for (size_t i = 0; i < total_experts; ++i) {
                    const auto& x = pack.experts[i];
                    tab[i].base = d_sec4 + r4_off[i];
                    tab[i].w2off = r4_w2off[i];
                    if (const uint8_t rc1 = ncx::r4_code_for(x.c1)) tab[i].c1 = rc1;
                    if (const uint8_t rc2 = ncx::r4_code_for(x.c2)) tab[i].c2 = rc2;
                }
                d_exp = dalloc<ncx::ExpDesc>(tab.size());
                CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                if (!std::getenv("NCX_W2P")) ncx::set_expert_shapes(acfg.w1_rows_per_warp, 4, acfg.expert_int8 ? 1 : 0);
                std::fprintf(stderr, "[ncx] experts: FULL (100%% R4), %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
                return;
            }
            // Pack all GGUF experts sequentially into d_sec4 (16-byte aligned + 16-byte tail slack for Wave-3 direct loads)
            // using parallel threads + pinned staging.
            std::vector<uint64_t> dst_off(total_experts, 0);
            uint64_t cur = 0;
            for (size_t i = 0; i < total_experts; ++i) {
                cur = (cur + 15ull) & ~15ull;
                dst_off[i] = cur;
                cur += pack.experts[i].bytes;
            }
            const uint64_t sec4_bytes = cur + 16ull;
            planned_bytes = used_now + sec4_bytes;
            d_sec4 = dalloc<uint8_t>((size_t)sec4_bytes, &bytes_experts);
            CK(cudaMemset(d_sec4 + cur, 0, 16u));
            bool use_zs = false;
            const size_t n_moe_l = pack.moe_ids.size();
            std::vector<size_t> zs_stride(n_moe_l, 0);
            std::vector<uint8_t> zs_l_ok(n_moe_l, 0);
            uint64_t zs_total_bytes = 0;
            int zs_layers_cnt = 0;
            if (sm120_ready && zs_env != 0 && n_moe_l > 0) {
                for (size_t ms = 0; ms < n_moe_l; ++ms) {
                    if (!sm120_l_ok[ms]) continue;
                    const int c2 = pack.experts[ms * NEXP].c2;
                    const size_t sb = ncx::sm120::zeroskip_w2_bytes(c2);
                    if (sb == 0) continue;
                    zs_stride[ms] = sb;
                    zs_l_ok[ms] = 1;
                    zs_total_bytes += (uint64_t)sb * (uint64_t)NEXP;
                    ++zs_layers_cnt;
                }
                if (zs_layers_cnt > 0 && n4 + zs_total_bytes + (4ull << 30) <= avail) {
                    d_sm120_zs_layers.assign(n_moe_l, nullptr);
                    bool alloc_ok = true;
                    for (size_t ms = 0; ms < n_moe_l; ++ms) {
                        if (!zs_l_ok[ms]) continue;
                        if (cudaMalloc(&d_sm120_zs_layers[ms], zs_stride[ms] * (size_t)NEXP) != cudaSuccess) {
                            (void)cudaGetLastError();
                            alloc_ok = false;
                            break;
                        }
                    }
                    if (alloc_ok) {
                        use_zs = true;
                        bytes_experts += (size_t)zs_total_bytes;
                    } else {
                        for (auto*& p : d_sm120_zs_layers) { if (p) { cudaFree(p); p = nullptr; } }
                        d_sm120_zs_layers.clear();
                        std::fill(zs_l_ok.begin(), zs_l_ok.end(), 0);
                    }
                } else {
                    std::fill(zs_l_ok.begin(), zs_l_ok.end(), 0);
                }
            }
            const int NT = use_zs ? 8 : 4;
            size_t max_zs_sb = 0;
            for (size_t sb : zs_stride) if (sb > max_zs_sb) max_zs_sb = sb;
            std::vector<std::thread> th;
            std::atomic<size_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    uint8_t* zs_hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, (size_t)max_slab));
                    if (use_zs && max_zs_sb > 0) CK(cudaMallocHost(&zs_hb, max_zs_sb));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const size_t i = next.fetch_add(1);
                        if (i >= total_experts) break;
                        const auto& x = pack.experts[i];
                        if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "gguf expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + dst_off[i], hb, x.bytes, cudaMemcpyHostToDevice, s2));
                        if (use_zs) {
                            const size_t ms = i / (size_t)NEXP;
                            const size_t e  = i % (size_t)NEXP;
                            if (zs_l_ok[ms]) {
                                if (!ncx::sm120::zeroskip_repack_w2(x.c2, hb + x.w2off, zs_hb)) {
                                    std::fprintf(stderr, "zeroskip_repack_w2 failed\n");
                                    std::exit(8);
                                }
                                CK(cudaMemcpyAsync(d_sm120_zs_layers[ms] + e * zs_stride[ms], zs_hb, zs_stride[ms], cudaMemcpyHostToDevice, s2));
                            }
                        }
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    if (zs_hb) CK(cudaFreeHost(zs_hb));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + dst_off[i];
            h_tab_raw = tab;
            if (v3_ready) {
                std::vector<const uint8_t*> h_w1(total_experts), h_w2(total_experts);
                for (size_t i = 0; i < total_experts; ++i) {
                    h_w1[i] = d_sec4 + dst_off[i];
                    h_w2[i] = d_sec4 + dst_off[i] + pack.experts[i].w2off;
                }
                d_sm120_w1_ptrs = dalloc<const uint8_t*>(total_experts);
                d_sm120_w2_ptrs = dalloc<const uint8_t*>(total_experts);
                CK(cudaMemcpy(d_sm120_w1_ptrs, h_w1.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_sm120_w2_ptrs, h_w2.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                sm120_v3_layer_ok = std::move(v3_l_ok);
                d_exp = dalloc<ncx::ExpDesc>(tab.size());
                CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                ncx::set_iq_dedup(false);
                std::fprintf(stderr, "[ncx] experts: FULL + sm120a Wave-3 xl (%d/%zu layers, 0 extra VRAM), %.2f GiB in VRAM, %.1fs\n",
                             v3_n_ok, n_moe_l, bytes_experts / 1073741824.0, now_s() - t0);
                return;
            }
            if (sm120_ready) {
                std::vector<const uint8_t*> h_w1(total_experts), h_w2(total_experts);
                for (size_t i = 0; i < total_experts; ++i) {
                    const size_t ms = i / (size_t)NEXP;
                    const size_t e  = i % (size_t)NEXP;
                    h_w1[i] = d_sec4 + dst_off[i];
                    h_w2[i] = (use_zs && zs_l_ok[ms]) ? (d_sm120_zs_layers[ms] + e * zs_stride[ms]) : (d_sec4 + dst_off[i] + pack.experts[i].w2off);
                }
                d_sm120_w1_ptrs = dalloc<const uint8_t*>(total_experts);
                d_sm120_w2_ptrs = dalloc<const uint8_t*>(total_experts);
                CK(cudaMemcpy(d_sm120_w1_ptrs, h_w1.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_sm120_w2_ptrs, h_w2.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                sm120_iq_on = true;
                sm120_zs_on = use_zs;
                sm120_layer_ok = std::move(sm120_l_ok);
                sm120_zs_layer = std::move(zs_l_ok);
                d_exp = dalloc<ncx::ExpDesc>(tab.size());
                CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                ncx::set_iq_dedup(false);
                std::fprintf(stderr, "[ncx] experts: FULL + sm120a Wave-2 PDL (%d/%zu layers)%s, %.2f GiB in VRAM, %.1fs\n",
                             sm120_n_ok, n_moe_l,
                             use_zs ? " + Task19 W2 zero-skip (split allocs)" : "",
                             bytes_experts / 1073741824.0, now_s() - t0);
                return;
            }
            // Surplus-VRAM partial evictable R4 cache (e.g. 48 GB cards): repack hottest IQ1-IQ3 experts
            size_t r4_repacked_n = 0;
            if (r4_exp_env && any_r4 && avail > n4 + (2ull << 30)) {
                const size_t extra_cap = avail - n4 - (2ull << 30);
                std::vector<size_t> prio;
                prio.reserve(total_experts);
                for (size_t i = 0; i < total_experts; ++i) {
                    if (ncx::r4_code_for(pack.experts[i].c1) && ncx::r4_code_for(pack.experts[i].c2)) prio.push_back(i);
                }
                std::stable_sort(prio.begin(), prio.end(), [&](size_t a, size_t b) {
                    return pack.experts[a].p_hit > pack.experts[b].p_hit;
                });
                const size_t slab_r4 = (size_t)(2ull * R4_MAT_BYTES);
                const size_t n_fit = std::min(prio.size(), extra_cap / slab_r4);
                if (n_fit >= 64) {
                    const size_t eb = n_fit * slab_r4;
                    if (cudaMalloc(&d_r4_extra, eb) == cudaSuccess) {
                        r4_extra_bytes = eb;
                        bytes_experts += eb;
                        r4_extra_active = true;
                        for (size_t k = 0; k < n_fit; ++k) {
                            const size_t i = prio[k];
                            const auto& x = pack.experts[i];
                            uint8_t* dst = d_r4_extra + k * slab_r4;
                            ncx::launch_repack_iq_to_r4(x.c1, tab[i].base, dst, (size_t)(IDIM * LAT / 256), st);
                            ncx::launch_repack_iq_to_r4(x.c2, tab[i].base + x.w2off, dst + R4_MAT_BYTES, (size_t)(IDIM * LAT / 256), st);
                            tab[i].base = dst;
                            tab[i].w2off = (uint32_t)R4_MAT_BYTES;
                            tab[i].c1 = ncx::r4_code_for(x.c1);
                            tab[i].c2 = ncx::r4_code_for(x.c2);
                        }
                        CK(cudaStreamSynchronize(st));
                        r4_repacked_n = n_fit;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
            d_exp = dalloc<ncx::ExpDesc>(tab.size());
            CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            ncx::set_iq_dedup(false);
            if (r4_repacked_n > 0)
                std::fprintf(stderr, "[ncx] experts: FULL + %zu/%zu R4 cache (evictable %.2f GiB), %.2f GiB total in VRAM, %.1fs\n",
                             r4_repacked_n, total_experts, r4_extra_bytes / 1073741824.0, bytes_experts / 1073741824.0, now_s() - t0);
            else
                std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
            return;
        }
#endif
        planned_bytes = used_now + n4;
        d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
        if (false) {
        } else {
            // sequential large pread() into pinned buffers by 4 threads, each with its own stream (disk read overlaps the copy)
            const size_t CH = 128ull << 20;
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<uint64_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(dev));
                    uint8_t* hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, CH));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const uint64_t o = next.fetch_add(CH);
                        if (o >= n4) break;
                        const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                        if (!pack.pread_all(hb, pack.sec_off[4] + own_off + o, n)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + o, hb, n, cudaMemcpyHostToDevice, s2));
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = own[i] ? d_sec4 + (pack.experts[i].off - pack.sec_off[4] - own_off) : nullptr;
        }
        d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
        return;
    }
    // ---- POOL ----
    // Exact-size packing: the hot slots are as large as the slab of the expert seeded into them (the pack mixes slab sizes from
    // 1680 to 3264 KiB), the scratch slots used by prefill batches stay uniform at the largest size.
    size_t pool_bytes = avail & ~(size_t)16383;
#if defined(STRATA_USE_HIP)
    // Explicit override (NCX_W2_COLSKIP=1) in POOL mode: strictly OPT-IN (OOTB never evicts hot experts!).
    // Allocates per-layer split col-W2 buffers for A/B & parity verification on cards where the model runs in POOL mode.
    std::vector<size_t> pool_col_exp_bytes;
    int pool_col_layers_ok = 0;
    if (pack.is_gguf && !peer) {
        const char* col_env_s = std::getenv("NCX_W2_COLSKIP");
        if (col_env_s && std::atoi(col_env_s) > 0) {
            const int n_moe = (int)pack.moe_ids.size();
            const int req_layers = std::getenv("NCX_W2_COLSKIP_LAYERS")
                ? std::max(0, std::atoi(std::getenv("NCX_W2_COLSKIP_LAYERS")))
                : 4;
            const size_t max_col_budget = pool_bytes / 2;  // keep >= 50% of VRAM for the hot expert pool
            hip_colw2_layer_on.assign((size_t)n_moe, 0);
            d_hip_colw2_layers.assign((size_t)n_moe, nullptr);
            pool_col_exp_bytes.assign((size_t)n_moe, 0);
            size_t col_used = 0;
            for (int ms = 0; ms < n_moe && pool_col_layers_ok < req_layers; ++ms) {
                const int c2 = pack.experts[(size_t)ms * NEXP].c2;
                const size_t eb = ncx::hip_colw2_expert_bytes(c2);
                if (eb == 0) continue;
                bool same = true;
                for (int e = 1; e < NEXP; ++e) {
                    if (pack.experts[(size_t)ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                }
                if (!same) continue;
                const size_t lb = eb * (size_t)NEXP;
                if (col_used + lb > max_col_budget) break;
                uint8_t* pl = nullptr;
                if (cudaMalloc(&pl, lb) != cudaSuccess) { (void)cudaGetLastError(); break; }
                d_hip_colw2_layers[(size_t)ms] = pl;
                hip_colw2_layer_on[(size_t)ms] = 1;
                pool_col_exp_bytes[(size_t)ms] = eb;
                col_used += lb;
                ++pool_col_layers_ok;
            }
            if (pool_col_layers_ok > 0) {
                hip_colw2_bytes = col_used;
                bytes_experts += col_used;
                pool_bytes = (pool_bytes > col_used ? (pool_bytes - col_used) : 0) & ~(size_t)16383;
            }
        }
    }
#endif
    std::vector<int> order(total_experts);
    std::iota(order.begin(), order.end(), 0);
    // Traffic-density + layer-priority sorting (p_hit * layer_slot_weight / slab_bytes): packs more expected hits per byte of VRAM, pinned RAM, and pageable RAM.
    // Fallback when all experts carry a uniform (or missing) routing prior: interleave round-robin across layers (rank_in_layer first, then layer weight) so no large-slab layer is starved.
    static const bool sort_density = !std::getenv("NCX_SORT_DENSITY") || std::atoi(std::getenv("NCX_SORT_DENSITY")) != 0;
    float p_min = total_experts ? pack.experts[0].p_hit : 0.f;
    float p_max = p_min;
    for (size_t i = 1; i < total_experts; ++i) {
        const float ph = pack.experts[i].p_hit;
        if (ph < p_min) p_min = ph;
        if (ph > p_max) p_max = ph;
    }
    const bool uniform_prior = (p_max <= 0.f) || ((p_max - p_min) <= 1e-7f * std::max(1.0f, p_max));
    if (uniform_prior) {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const int ea = a % NEXP, eb = b % NEXP;
            if (ea != eb) return ea < eb;
            const float lwa = layer_slot_weight(a / NEXP);
            const float lwb = layer_slot_weight(b / NEXP);
            if (lwa != lwb) return lwa > lwb;
            return (a / NEXP) < (b / NEXP);
        });
    } else {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const auto& xa = pack.experts[(size_t)a];
            const auto& xb = pack.experts[(size_t)b];
            const double wa = (double)xa.p_hit * (double)layer_slot_weight(a / NEXP);
            const double wb = (double)xb.p_hit * (double)layer_slot_weight(b / NEXP);
            if (sort_density) {
                const double da = wa / (double)std::max<uint32_t>(1u, xa.bytes);
                const double db = wb / (double)std::max<uint32_t>(1u, xb.bytes);
                if (da != db) return da > db;
            }
            return wa > wb;
        });
    }
    // One filtered order drives slot sizing, RAM pinning, calibration and seeding in --peer-pool / --layer-split / --tp 2 pool modes.
    if (peer) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return peer_own1[(size_t)g] != 0; }), order.end());
    if (split_on()) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return !own[(size_t)g]; }), order.end());
    if (tp_on() && !tp_own.empty()) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return tp_own[(size_t)g] != (uint8_t)tp_rank; }), order.end());
    // Graceful OOM backoff (Issue #10435): if desktop compositor / driver fragmentation rejects the full pool allocation, step down cleanly instead of exiting.
    // When elastic KV is active, back the pool with VMM (PoolArena) with a fine 2 MiB upper tail so tail hot slots can transfer
    // physical handles directly into KvArena via take_chunk() / give_chunk() (--kv-grow) with zero driver churn.
#if defined(STRATA_USE_HIP)
    const size_t pool_chunk_hint = 64ull << 20;
    const bool want_pool_vmm = kv_elastic;
#else
    const size_t pool_chunk_hint = 16ull << 20;
    const bool want_pool_vmm = kv_elastic || vision_ondemand_gpu;
#endif
    const size_t vis_fine_tail = vision_ondemand_gpu ? (size_t)(3072ull << 20) : 0;
    // A static fallback cannot lend VRAM to any slot. Cover all the independent arenas.
    size_t kv_reserved = 0;
    if (kv_elastic) {
        for (int i = 0; i < batch_slots; ++i) kv_reserved += slot_kv(i).reserved_bytes();
    }
    const size_t kv_fine_tail = std::min<size_t>(pool_bytes, std::max(kv_elastic ? (kv_reserved + ((size_t)128 << 20)) : (size_t)0, vis_fine_tail));
    for (int attempt = 0; attempt < 8; ++attempt) {
        const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);
        if (neq < MIN_POOL_SLOTS) { std::fprintf(stderr, "[ncx] VRAM budget too small for the expert pool (%d slots; minimum %d)\n", neq, MIN_POOL_SLOTS); std::exit(6); }
        if (want_pool_vmm && pool_arena.init(dev, pool_bytes, pool_chunk_hint, std::min(pool_bytes, kv_fine_tail))) {
            pool_elastic = true;
            tier.d_pool = pool_arena.base();
            pool_bytes = pool_arena.mapped_bytes();
            bytes_experts += pool_bytes;
            break;
        }
        // If PoolArena VMM failed while kv_elastic is ON, the static cudaMalloc/hipMalloc fallback cannot shrink or
        // lend chunks at runtime — hold the full elastic KV growth budget + headroom so ensure_kv_for() never OOMs!
        size_t static_bytes = pool_bytes;
        if (kv_elastic) {
            const size_t kv_hold = kv_reserved + (256ull << 20);
            const size_t min_bytes = (size_t)MIN_POOL_SLOTS * tier.slot_bytes;
            if (static_bytes > kv_hold + min_bytes) {
                static_bytes = (static_bytes - kv_hold) & ~(size_t)16383;
            } else if (static_bytes > min_bytes) {
                static_bytes = min_bytes & ~(size_t)16383;
            }
        }
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, static_bytes) == cudaSuccess) {
            tier.d_pool = p;
            pool_bytes = static_bytes;
            bytes_experts += pool_bytes;
            if (kv_elastic) {
                std::fprintf(stderr, "[ncx] elastic pool VMM unavailable; using static pool %.2f GiB (reserved %.2f GiB headroom for elastic KV)\n",
                             pool_bytes / 1073741824.0, (kv_reserved + (256ull << 20)) / 1073741824.0);
            }
            break;
        }
        (void)cudaGetLastError();
        const size_t step = 256ull << 20;
        if (pool_bytes <= step + (size_t)MIN_POOL_SLOTS * tier.slot_bytes) {
            std::fprintf(stderr, "[ncx] VRAM allocation failed for expert pool (%.2f GiB)\n", pool_bytes / 1073741824.0);
            std::exit(2);
        }
        pool_bytes = (pool_bytes - step) & ~(size_t)16383;
        std::fprintf(stderr, "[ncx] expert pool cudaMalloc retry at %.2f GiB\n", pool_bytes / 1073741824.0);
    }
    const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);
    tier.nscratch = std::min(std::max(acfg.scratch_min, neq / std::max(1, acfg.scratch_div)), acfg.scratch_max);
    tier.nscratch = std::max(2, std::min(tier.nscratch, std::max(2, neq / 2)));
    const size_t scratch_bytes = (size_t)tier.nscratch * tier.slot_bytes;
    const size_t hot_bytes = pool_bytes - scratch_bytes;
    {
        const int min_full = std::min<int>(std::max(0, neq - tier.nscratch), 16);
        size_t off = pool_elastic ? scratch_bytes : 0;
        const size_t hot_limit = off + hot_bytes;
        int nh = 0, nfull = 0;
        if (pool_elastic) {
            // Elastic VMM pool: place scratch at [0, scratch_bytes) and max-slab hot slots FIRST so tail shrinking
            // for long-context KV growth never unmaps scratch or leaves pick_victim without a max-slab slot.
            for (int i = 0; i < min_full && off + tier.slot_bytes <= hot_limit && nh < (int)order.size(); ++i) {
                tier.slot_off.push_back(off);
                tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
                off += tier.slot_bytes;
                ++nh;
                ++nfull;
            }
            for (size_t oi = (size_t)nh; oi < order.size(); ++oi) {
                const uint32_t b = pack.experts[(size_t)order[oi]].bytes;
                if (off + b > hot_limit) break;
                tier.slot_off.push_back(off);
                tier.slot_cap.push_back(b);
                off += b;
                ++nh;
                if (b >= tier.slot_bytes) ++nfull;
            }
        } else {
            for (int g : order) {
                // A peer can take every large hot slab. Keep one slot able to admit any decode miss.
                const uint32_t b = (peer && nh == 0) ? max_slab : pack.experts[(size_t)g].bytes;
                if (off + b > hot_limit) break;
                tier.slot_off.push_back(off);
                tier.slot_cap.push_back(b);
                off += b;
                ++nh;
                if (b >= tier.slot_bytes) ++nfull;
            }
            // Guarantee at least min_full max-slab hot slots so pick_victim never deadlocks on largest slabs.
            if (nfull < min_full && nh > 0) {
                while (nh > 0 && hot_limit - off < (size_t)(min_full - nfull) * tier.slot_bytes) {
                    const uint32_t cap = tier.slot_cap.back();
                    if (cap >= tier.slot_bytes) --nfull;
                    off -= cap;
                    tier.slot_off.pop_back();
                    tier.slot_cap.pop_back();
                    --nh;
                }
                while (nfull < min_full && off + tier.slot_bytes <= hot_limit && nh < (int)total_experts) {
                    tier.slot_off.push_back(off);
                    tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
                    off += tier.slot_bytes;
                    ++nh;
                    ++nfull;
                }
            }
        }
        tier.nhot = nh;
        tier.nhot_active = nh;
        size_t sc_off = pool_elastic ? 0 : off;
        for (int i = 0; i < tier.nscratch; ++i) {
            tier.slot_off.push_back(sc_off);
            tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
            sc_off += tier.slot_bytes;
        }
        tier.nslots = nh + tier.nscratch;
    }
    planned_bytes = used_now + pool_bytes;
    tier.slot_g.assign((size_t)tier.nslots, -1);
    tier.last.assign((size_t)tier.nslots, 0);
    tier.res.assign(total_experts, -1);
    tier.pin_ptr.assign(total_experts, nullptr);
    tier.pin_dev.assign(total_experts, nullptr);
    tier.miss_heat.assign(total_experts, 0);
    tier.heat.assign(total_experts, 0.f);
    for (size_t i = 0; i < total_experts; ++i) tier.heat[i] = std::min(2.0f, std::max(0.05f, pack.experts[i].p_hit * 25.0f));  // gentle prior [0.05..2.0] so active prompt locality adapts within 2-3 hits
    CK(cudaStreamCreateWithFlags(&stc, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_copy, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) { CK(cudaEventCreateWithFlags(&ev_cp[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming)); }
    {
        int thr = cpu_threads;
        if (thr < 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            thr = (hc >= 8) ? (int)std::min<unsigned>(16, std::max(4u, hc / 2)) : 0;
        }
        if (cpu_threads < 0 && thr == 0 && acfg.cpu_on_pool_frac > 0 && (double)tier.nslots < acfg.cpu_on_pool_frac * (double)total_experts) thr = (int)std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency()));  // sp-fleet: Turing with a small pool
        const char* cpu_env = std::getenv("NCX_CPU_EXPERTS");
        const bool cpu_explicit = (cpu_threads >= 0) || (cpu_env != nullptr);
        const int probe_thr = cpu_env ? std::atoi(cpu_env) : thr;
#if defined(STRATA_USE_HIP)
        // AMD / HIP: probe pinned H2D bandwidth with ASPM wake-up retries (PR #10436) so Gen1 idle sleep never misclassifies fast links.
        if (probe_thr > 0) {
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t pb = 32u << 20;
            if (cudaMallocHost(&hp, pb) == cudaSuccess && cudaMalloc(&dp, pb) == cudaSuccess) {
                double gbs = 0.0;
                for (int rep = 0; rep < 4; ++rep) {
                    cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                    cudaStreamSynchronize(st);
                    const double t0 = now_s();
                    for (int r = 0; r < 3; ++r) cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                    cudaStreamSynchronize(st);
                    const double cur = 3.0 * pb / std::max(1e-6, now_s() - t0) / 1e9;
                    if (cur > gbs) gbs = cur;
                    if (rep >= 1 && gbs >= 10.0) break;
                    if (cur < 10.0 && rep < 3) std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                link_gbs = gbs;
                if (!cpu_explicit) {
                    const double cut = acfg.cpu_off_link_gbs > 0.f ? (double)acfg.cpu_off_link_gbs : 18.0;
                    const bool fast_link = gbs >= cut;
                    // #10876: calibrate CPU expert compute vs PCIe slab copy on fast AMD links unless the arch explicitly disables CPU experts on fast links (RDNA4: +22-26% plain decode & bit-exact parity).
                    if (fast_link && (acfg.cpu_off_on_fast_link || (std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0))) {
                        thr = 0;
                        cpu_max_pinned = 0;
                        cpu_max_pageable = 0;
                    } else if (fast_link) {
                        cpu_calib = true;
                    } else {
                        cpu_admit = 2;
                    }
                    std::fprintf(stderr, "[ncx] pinned H2D probe: %.1f GB/s%s\n", gbs,
                                 cpu_calib ? " -> CPU experts to be timed against the copy path"
                                           : (fast_link ? " -> CPU expert pool off (copy the slab instead)" : ""));
                } else {
                    std::fprintf(stderr, "[ncx] pinned H2D probe: %.1f GB/s (CPU experts explicit: %d threads)\n", gbs, probe_thr);
                }
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
            (void)cudaGetLastError();
        }
#endif
        // Ampere class: when the pool already holds a large share of the experts the PCIe copy path is faster than computing the misses on the CPU (3090: 90.7 vs 83.7-85.5 tok/s)
        if (!cpu_explicit && acfg.cpu_off_pool_frac > 0 && (double)tier.nslots >= acfg.cpu_off_pool_frac * (double)total_experts) thr = 0;
        if (probe_thr > 0 && link_gbs <= 0.0) {
            // Probe pinned H2D bandwidth with ASPM / Gen1 idle wake-up retry (PR #10436) using a light 32 MiB buffer so 8 GB cards never OOM during probe.
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t nb = (size_t)32 << 20;
            if (acfg.cpu_off_link_gbs > 0 && cudaMallocHost(&hp, nb) == cudaSuccess && cudaMalloc(&dp, nb) == cudaSuccess) {
                double best_gbs = 0.0;
                for (int rep = 0; rep < 4; ++rep) {
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    const double tb = now_s();
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    const double cur = (2.0 * (double)nb) / std::max(1e-6, now_s() - tb) / 1e9;
                    if (cur > best_gbs) best_gbs = cur;
                    if (rep >= 1 && best_gbs >= 10.0) break;
                    if (cur < 10.0 && rep < 3) std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                link_gbs = best_gbs;
                if (!cpu_explicit) {
                    const bool fast_link = link_gbs >= acfg.cpu_off_link_gbs;
                    // sp-itl: a fast link times CPU experts against copies, unless the arch explicitly disables CPU experts on fast links (RDNA4: +22-26% plain decode & bit-exact parity).
                    if (fast_link && (acfg.cpu_off_on_fast_link || (std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0))) {
                        thr = 0;
                        cpu_max_pinned = 0;
                        cpu_max_pageable = 0;
                    } else if (fast_link) {
                        cpu_calib = true;
                    } else {
                        cpu_admit = 2;  // slow link: promote an expert into VRAM after the 2nd CPU-served miss (3 -> 2: +4% 5060 Ti, +5% 4070 Ti)
                    }
                    std::fprintf(stderr, "[ncx] host link %.1f GB/s (pinned H2D): CPU experts %s (off at >= %.0f GB/s)\n", link_gbs, cpu_calib ? "to be timed against the copy path" : thr > 0 ? "on" : "off", acfg.cpu_off_link_gbs);
                } else {
                    std::fprintf(stderr, "[ncx] host link %.1f GB/s (pinned H2D): CPU experts explicit (%d threads)\n", link_gbs, probe_thr);
                }
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
            (void)cudaGetLastError();
        }
        if (cpu_env) thr = std::atoi(cpu_env);
        if (const char* v = std::getenv("NCX_CPU_ADMIT")) cpu_admit = std::max(1, std::atoi(v));
        if (thr > 0) {
            const size_t cpu_t = (size_t)std::max(1, std::min(Tmax, 8));
            const size_t cpu_t_alloc = (cpu_short_max_t > 8 && !arch.integrated)
                ? (size_t)std::max<int>((int)cpu_t, std::min(Tmax, cpu_short_max_t))
                : cpu_t;
            cpu_jobs_cap = (cpu_t_alloc > 8)
                ? std::max<size_t>(cpu_t * TOPK, (size_t)std::min<int>((int)cpu_t_alloc * TOPK, (cpu_short_max_t > 128) ? 1024 : (int)CPU_SHORT_MAX_JOBS))
                : (cpu_t * TOPK);
            cpool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
            h_lat.assign(cpu_t_alloc * LAT, 0);
            h_zf.assign(cpu_t_alloc * LAT, 0.f);
            h_ycpu.assign(cpu_jobs_cap * LAT, 0.f);
            // P13 (#11142): pin h_lat and h_ycpu on BOTH CUDA and HIP so async D2H/H2D never stalls the host thread.
            h_lat_registered = (cudaHostRegister(h_lat.data(), h_lat.size() * 2, cudaHostRegisterPortable) == cudaSuccess);
            h_ycpu_registered = (cudaHostRegister(h_ycpu.data(), h_ycpu.size() * 4, cudaHostRegisterPortable) == cudaSuccess);
            if (!h_lat_registered || !h_ycpu_registered) (void)cudaGetLastError();
            d_ycpu = dalloc<float>(cpu_jobs_cap * LAT);
            d_cpidx = dalloc<int>(cpu_jobs_cap);
            if (cpu_mapped) {
                const size_t nm = (size_t)8 * TOPK;
                if (cudaHostAlloc((void**)&h_ycpu_m, nm * LAT * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_ycpu_m, h_ycpu_m, 0) != cudaSuccess ||
                    cudaHostAlloc((void**)&h_cpidx_m, nm * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_cpidx_m, h_cpidx_m, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    cpu_mapped = false;
                }
            }
            std::fprintf(stderr, "[ncx] CPU experts: %d threads (%s), misses of decode steps are computed in place from RAM; promotion after %d misses\n", thr, cpool->isa(), cpu_admit);
        }
#if !defined(STRATA_USE_HIP)
        {
            // P10/P20: disable IQ verify dedup by default on BW_BIG/ADA/AMPERE/GB10, fast-link BW_SMALL (>=18 GB/s), and IQ2_XXS;
            // keep dedup enabled only on slow-link (<18 GB/s) BW_SMALL IQ3_S/IQ2_S builds (NCX_IQ_DEDUP=0|1 always overrides).
            const bool fast_link = (link_gbs <= 0.0) || (link_gbs >= acfg.cpu_off_link_gbs);
            const bool want_dedup = (arch.cls == ncx::ArchClass::BW_SMALL) && !fast_link && !is_iq2_xxs_build();
            ncx::set_iq_dedup(want_dedup);
        }
#endif
    }
    // Priority order for host RAM tiers: place non-resident experts first (hottest misses that actually stream over PCIe),
    // then coldest VRAM-resident experts (evicted first by pp_begin / LRU), so pinned RAM ceilings never waste capacity on always-hot VRAM experts.
    std::vector<int> ram_order;
    ram_order.reserve(total_experts);
    {
        const size_t hot_n = std::min<size_t>((size_t)tier.nhot, order.size());
        for (size_t i = hot_n; i < order.size(); ++i) ram_order.push_back(order[i]);
        for (size_t i = hot_n; i-- > 0;) ram_order.push_back(order[i]);
    }
    // #12479: pre-allocate the small (~43 MB) pinned staging ring BEFORE the large pinned expert tier so that on
    // Windows CUDA 13.3+ WDDM, hitting the driver's pinning ceiling on the expert tier can never poison h_stage with
    // CUDA_ERROR_ALREADY_MAPPED (208) and force synchronous copies.
    if (!tier.full) (void)ensure_stage();

    // pinned host copy of the hottest non-resident slabs (RAM tier); overflow fills ordinary pageable RAM before falling back to PACK/SSD
    // When CPU vision is loaded, reserve extra host RAM headroom (~3 GiB) for image decode/encoding buffers (#10739).
