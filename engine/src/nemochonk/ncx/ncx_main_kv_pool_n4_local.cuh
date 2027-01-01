// ncx: ncx_main_kv_pool_n4_local.cuh - part 01 of the ncx_main split. N4_local

#pragma once

    const uint64_t n4_local = peer ? (n4 > peer->shard_bytes(1) ? n4 - peer->shard_bytes(1) : 0) : n4;
    {
        double pageable_gib = 0.0;
        if (const char* v = std::getenv("NCX_PAGEABLE_RAM_GIB")) {
            pageable_gib = std::atof(v);
        } else if (tier.pin_bytes < n4_local && ram_gib != 0.0) {
#if defined(_WIN32)
            const bool skip_uma = arch.integrated && ram_gib < 0 && !std::getenv("NCX_UMA_RAM_TIER");
#else
            const bool skip_uma = false;
#endif
            if (!skip_uma) {
                ncx_trim_working_set(&pack);
                const double avail_now_gib = ncx_host_avail_bytes() / 1073741824.0;
                const double pg_keep = std::getenv("NCX_RAM_KEEP_GIB") ? keep_gib : std::max(keep_gib, vision_loaded_cpu ? 6.0 : 4.0);
                double pg_commit_avail = -1.0, pg_commit_total = -1.0;
                const double pg_commit_usable = ncx_host_commit_usable_gib(vision_loaded_cpu, &pg_commit_avail, &pg_commit_total);
                const char* tot_env = std::getenv("NCX_RAM_TOTAL_GIB");
                const double ram_total_env_gib = tot_env ? std::atof(tot_env) : -1.0;
                bool pg_commit_clamped = false;
                pageable_gib = ncx::compute_pageable_budget_gib(
                    ram_gib, tier.pin_bytes / 1073741824.0, avail_now_gib, pg_keep,
                    pg_commit_usable, ram_total_env_gib, &pg_commit_clamped);
                if (pg_commit_clamped) {
                    std::fprintf(stderr, "[ncx] Windows commit headroom: capping pageable RAM to %.2f GiB (avail commit %.2f / %.2f GiB)\n",
                                 pageable_gib, pg_commit_avail, pg_commit_total);
                }
            }
        }
        if (pageable_gib > 0.05 && std::isfinite(pageable_gib) && tier.pin_bytes < n4_local) {
            double req_gib = pageable_gib;
            for (int attempt = 0; attempt < 2 && req_gib > 0.05; ++attempt) {
                try {
                    const double requested = req_gib * 1073741824.0;
                    const uint64_t budget = requested >= (double)(n4_local - tier.pin_bytes) ? (n4_local - tier.pin_bytes) : (uint64_t)requested;
                    std::vector<int64_t> offsets(total_experts, -1);
                    std::vector<int> pageable;
                    uint64_t off = 0;
                    for (int g : ram_order) {
                        if (tier.is_pinned(g)) continue;  // no duplicate pinned/pageable homes
                        const uint32_t bytes = pack.experts[(size_t)g].bytes;
                        if (off + bytes > budget) break;
                        offsets[(size_t)g] = (int64_t)off;
                        off += bytes;
                        pageable.push_back(g);
                    }
                    if (off > 0) {
                        std::unique_ptr<uint8_t[]> data(new uint8_t[(size_t)off]);  // uninitialized: pread_expert overwrites every slab without zero-faulting 2+ GiB
                        // P27: sort disk reads by ascending file offset for sequential NVMe/SSD streaming
                        std::sort(pageable.begin(), pageable.end(), [&](int a, int b) {
                            return pack.experts[(size_t)a].off < pack.experts[(size_t)b].off;
                        });
                        std::atomic<bool> read_ok{true};
                        std::atomic<size_t> next_idx{0};
                        const int nth = (int)std::min<size_t>(16, pageable.size());
                        std::vector<std::thread> th;
                        th.reserve((size_t)nth);
                        for (int t = 0; t < nth; ++t)
                            th.emplace_back([&]() {
                                while (read_ok.load(std::memory_order_relaxed)) {
                                    const size_t i0 = next_idx.fetch_add(8, std::memory_order_relaxed);
                                    if (i0 >= pageable.size()) break;
                                    const size_t i1 = std::min(i0 + 8, pageable.size());
                                    for (size_t i = i0; i < i1; ++i) {
                                        const int g = pageable[i];
                                        const ncx::Expert& x = pack.experts[(size_t)g];
                                        if (!pack.pread_expert(x, data.get() + offsets[(size_t)g])) {
                                            read_ok.store(false, std::memory_order_relaxed);
                                            return;
                                        }
                                    }
                                }
                            });
                        for (auto& t : th) t.join();
                        if (!read_ok.load()) {
                            std::fprintf(stderr, "[ncx] pageable RAM tier: pack read failed; all of its experts remain on PACK\n");
                        } else {
                            tier.pageable_off.swap(offsets);
                            tier.h_pageable = std::move(data);
                            tier.pageable_bytes = off;
                        }
                    }
                    break;
                } catch (const std::bad_alloc&) {
                    std::fprintf(stderr, "[ncx] pageable RAM tier: %.2f GiB allocation failed; retrying smaller\n", req_gib);
                    req_gib *= 0.5;
                }
            }
        }
    }
    // Split concurrent CPU miss compute + async background VRAM promotion calibration:
    // keep cpool alive on fast links so pageable/PACK misses (and optionally 1-2 cold pinned misses) compute in place
    // overlapped with GPU resident experts + mixer instead of stalling on staging copies or PCIe.
    if (cpool) {
        const bool slow_link = (link_gbs > 0.0 && link_gbs < acfg.cpu_off_link_gbs) || !cpu_calib;
        if (cpu_calib) {
            const int NJ = 3;
            std::vector<int> pick;
            for (size_t i = order.size(); i-- > 0 && (int)pick.size() < 4 * NJ;)
                if (tier.is_pinned(order[i]) && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
            if ((int)pick.size() >= NJ) {
                std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
                for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
                std::vector<double> ts3, ts1;
                double bytes = 0;
                // Issue #11546: 12 warmup reps + 20 timed reps using 25th-percentile (robust to Windows scheduler spikes).
                for (int rep = 0; rep < 32; ++rep) {
                    std::vector<ncx::NcxCpuExpertJob> js;
                    bytes = 0;
                    for (int k = 0; k < NJ; ++k) {
                        const int g = pick[(size_t)((rep * NJ + k) % (int)pick.size())];
                        ncx::NcxCpuExpertJob j;
                        j.slab = tier.pin_host_ptr(g);
                        j.w2off = h_tab_meta[(size_t)g].w2off;
                        j.c1 = h_tab_meta[(size_t)g].c1;
                        j.c2 = h_tab_meta[(size_t)g].c2;
                        j.flags = h_tab_meta[(size_t)g].flags | ncx::NCX_CPUX_FLAG_IMMUTABLE_W1;
                        j.z = zt.data() + (size_t)k * LAT;
                        j.zh = nullptr;
                        j.y = yt.data() + (size_t)k * LAT;
                        js.push_back(j);
                        bytes += pack.experts[(size_t)g].bytes;
                    }
                    const double t0c = now_s();
                    cpool->run(js.data(), NJ);
                    const double dt3 = now_s() - t0c;
                    const double t01 = now_s();
                    cpool->run(js.data(), 1);
                    const double dt1 = now_s() - t01;
                    if (rep >= 12) { ts3.push_back(dt3); ts1.push_back(dt1); }
                }
                std::sort(ts3.begin(), ts3.end());
                std::sort(ts1.begin(), ts1.end());
                const double t_cpu3 = ts3[ts3.size() / 4];
                const double t_cpu1 = ts1[ts1.size() / 4];
                double t_copy3 = bytes / (link_gbs * 1e9);
                bool copy_timed = false;
#if defined(STRATA_USE_HIP)
                // The copied experts also have to run on the GPU, and small copies do not reach link_gbs: time the real path (#11644).
                if (const double t = time_miss_copy_path(pick[0] / NEXP, NJ); t > 0) {
                    t_copy3 = t;
                    copy_timed = true;
                }
#endif
                const bool fast_cpu = t_cpu3 <= cpu_calib_ratio * t_copy3;
                cpu_max_pageable = 4;
                cpu_max_pinned = fast_cpu ? 4 : 0;
                promo_budget = 2;
                std::fprintf(stderr, "[ncx] CPU expert timing: 1 job %.0f us, %d jobs %.0f us vs %d slab copies %.0f us (%s, %.1f MiB, link %.1f GB/s): split cpu_max_pinned=%d cpu_max_pageable=%d\n",
                             1e6 * t_cpu1, NJ, 1e6 * t_cpu3, NJ, 1e6 * t_copy3, copy_timed ? "timed with their GPU compute" : "estimated", bytes / 1048576.0, link_gbs, cpu_max_pinned, cpu_max_pageable);
            } else {
                cpu_max_pinned = 0;
                cpu_max_pageable = 4;
                promo_budget = 2;
            }
        } else if (slow_link) {
            const double vram_cov = (double)tier.nhot / (double)std::max<size_t>(1, total_experts);
            const int low_vram_cap = (vram_cov < 0.30) ? std::min(24, std::max(8, cpool->threads() * 2)) : 8;
            cpu_max_pinned = low_vram_cap;
            cpu_max_pageable = low_vram_cap;
            promo_budget = 3;
        }
        if (const char* v = std::getenv("NCX_CPU_MAX_PINNED")) cpu_max_pinned = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("NCX_CPU_MAX_PAGEABLE")) cpu_max_pageable = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("NCX_PROMO_BUDGET")) promo_budget = std::max(0, std::atoi(v));
        if (cpu_max_pinned == 0 && (cpu_max_pageable == 0 || (tier.pageable_bytes == 0 && tier.pin_bytes >= n4_local))) {
            cpool.reset();
        } else {
            std::fprintf(stderr, "[ncx] split miss policy: cpu_max_pinned=%d cpu_max_pageable=%d async_promo=%s promo_budget=%d admit_margin=%.2f\n",
                         cpu_max_pinned, cpu_max_pageable, async_promo ? "on" : "off", promo_budget, admit_margin);
            // #12645: Calibrate amortized batch CPU throughput (whole-unit mode) so short prefills (T = 9..cpu_short_max_t)
            // self-balance missing RAM-backed experts across CPU cores and PCIe+GPU in parallel with zero env vars.
            if (!arch.integrated && link_gbs > 0.0 && cpu_short_max_t > 8 && h_lat.size() >= (size_t)9 * LAT) {
                const int nb_target = std::min(24, std::max(8, cpool->threads() * 2));
                std::vector<int> spick;
                spick.reserve((size_t)nb_target);
                for (int g : ram_order) {
                    if ((int)spick.size() >= nb_target) break;
                    const TierHome hm = source_home(g);
                    if ((hm == HOME_PINNED || hm == HOME_PAGEABLE) && pack.experts[(size_t)g].bytes > 0) spick.push_back(g);
                }
                const int nb = (int)spick.size();
                if (nb >= 4) {
                    std::vector<float> zs((size_t)nb * LAT), ys((size_t)nb * LAT);
                    for (size_t i = 0; i < zs.size(); ++i) zs[i] = 0.01f * (float)((int)(i % 37) - 18);
                    std::vector<ncx::NcxCpuExpertJob> js;
                    js.reserve((size_t)nb);
                    double sum_b = 0.0;
                    for (int k = 0; k < nb; ++k) {
                        const int g = spick[(size_t)k];
                        const TierHome hm = source_home(g);
                        ncx::NcxCpuExpertJob j;
                        j.slab = (hm == HOME_PINNED) ? tier.pin_host_ptr(g) : (tier.h_pageable.get() + tier.pageable_off[(size_t)g]);
                        j.w2off = h_tab_meta[(size_t)g].w2off;
                        j.c1 = h_tab_meta[(size_t)g].c1;
                        j.c2 = h_tab_meta[(size_t)g].c2;
                        j.flags = h_tab_meta[(size_t)g].flags;
                        j.z = zs.data() + (size_t)k * LAT;
                        j.zh = nullptr;
                        j.y = ys.data() + (size_t)k * LAT;
                        js.push_back(j);
                        sum_b += (double)pack.experts[(size_t)g].bytes;
                    }
                    cpool->run(js.data(), nb);  // 2 warmup reps
                    cpool->run(js.data(), nb);
                    double dts[5] = {};
                    for (int r = 0; r < 5; ++r) {
                        const double t0s = now_s();
                        cpool->run(js.data(), nb);
                        dts[r] = now_s() - t0s;
                    }
                    std::sort(dts, dts + 5);
                    cpu_short_job_s = std::max(1e-6, dts[1] / (double)nb);  // 25th-percentile (robust to OS scheduler spikes)
                    cpu_short_ref_bytes = sum_b / (double)nb;
                    std::fprintf(stderr, "[ncx] short-prefill hybrid CPU+GPU ON (T=9..%d, max_jobs=%zu): %.0f us/expert on %d CPU threads (%s) vs %.0f us/slab PCIe (%.1f GB/s)\n",
                                 cpu_short_max_t, cpu_jobs_cap, 1e6 * cpu_short_job_s, cpool->threads(), cpool->isa(),
                                 1e6 * cpu_short_ref_bytes / (link_gbs * 1e9), link_gbs);
                }
            }
        }
    }
    // seed the hot slots (everything but the scratch region) in descending prior order
    {
        const char* kh = std::getenv("NCX_KEEP_HOMELESS");
        keep_homeless = kh ? (std::atoi(kh) != 0)
                           : ((tier.pin_bytes + tier.pageable_bytes < n4_local) && tier.nhot > 64);
    }
    const int hot_slots = tier.nhot;
    const int n_seed = std::min(hot_slots, (int)order.size());
#if !defined(STRATA_USE_HIP)
    // read the experts of the VRAM pool ahead of their copies, not one at a time
    const bool seed_parallel = pp_readahead && n_seed > 1;
    if (seed_parallel) {
        std::vector<int> seed_slots((size_t)n_seed);
        for (int s = 0; s < n_seed; ++s) seed_slots[(size_t)s] = s;
        pp_read_pool.reset(new PPReadPool(Tier::NSTAGE));
        fetch_prefill_readahead_gs(order.data(), seed_slots.data(), n_seed, st);
        pp_read_pool.reset();  // prefill creates its own, smaller pool
    }
#else
    const bool seed_parallel = false;
#endif
    for (int s = 0; s < n_seed; ++s) {
        if (!seed_parallel) fetch_expert(order[(size_t)s], s);
        tier.res[(size_t)order[(size_t)s]] = s;
        tier.slot_g[(size_t)s] = order[(size_t)s];
        // P13: rank-ordered seed age so coldest seeded slots are evicted first instead of tying with slot 0 (hottest).
        tier.last[(size_t)s] = (uint64_t)(n_seed - s);
#if defined(STRATA_USE_HIP)
        // Windows WDDM / RDNA2 (#10343, #12671): flush the seeding queue periodically so thousands of queued
        // H2D copies never trip WDDM TDR / ULF (tighter 32-slab cadence on Windows RDNA2).
#if defined(_WIN32)
        const int seed_flush_mask = (arch.cls == ncx::ArchClass::RDNA2) ? 31 : 63;
#else
        const int seed_flush_mask = 63;
#endif
        if ((s & seed_flush_mask) == seed_flush_mask) CK(cudaStreamSynchronize(st));
#endif
    }
    if (tier.clock <= (uint64_t)n_seed + 1) tier.clock = (uint64_t)n_seed + 2;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    CK(cudaStreamSynchronize(st));
#if defined(STRATA_USE_HIP)
    if (pool_col_layers_ok > 0) {
        const int n_moe = (int)pack.moe_ids.size();
        uint8_t* hb = nullptr;
        uint8_t* d_tmp = nullptr;
        CK(cudaMallocHost(&hb, (size_t)max_slab));
        CK(cudaMalloc(&d_tmp, (size_t)max_slab));
        std::vector<const uint8_t*> h_col_ptrs(total_experts, nullptr);
        for (int ms = 0; ms < n_moe; ++ms) {
            if (!hip_colw2_layer_on[(size_t)ms]) continue;
            const size_t eb = pool_col_exp_bytes[(size_t)ms];
            for (int ex = 0; ex < NEXP; ++ex) {
                const int g = ms * NEXP + ex;
                const auto& x = pack.experts[(size_t)g];
                const uint8_t* w2_dev = nullptr;
                if (tier.res[(size_t)g] >= 0) {
                    w2_dev = tier.d_pool + tier.slot_off[(size_t)tier.res[(size_t)g]] + x.w2off;
                } else {
                    if (const uint8_t* hp = tier.pin_host_ptr(g)) {
                        CK(cudaMemcpyAsync(d_tmp, hp + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, st));
                    } else if (!tier.pageable_off.empty() && tier.pageable_off[(size_t)g] >= 0) {
                        std::memcpy(hb, tier.h_pageable.get() + tier.pageable_off[(size_t)g] + x.w2off, x.w2_raw_bytes);
                        CK(cudaMemcpyAsync(d_tmp, hb, x.w2_raw_bytes, cudaMemcpyHostToDevice, st));
                    } else {
                        if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "colw2 pool expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_tmp, hb + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, st));
                    }
                    w2_dev = d_tmp;
                }
                uint8_t* dst_col = d_hip_colw2_layers[(size_t)ms] + (size_t)ex * eb;
                ncx::launch_repack_iq_to_colw2_hip(x.c2, w2_dev, dst_col, st);
                if (w2_dev == d_tmp || (ex & 31) == 31) CK(cudaStreamSynchronize(st));
                h_col_ptrs[(size_t)g] = dst_col;
            }
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(d_tmp));
        CK(cudaFreeHost(hb));
        d_hip_colw2_ptrs = dalloc<const uint8_t*>(total_experts);
        CK(cudaMemcpy(d_hip_colw2_ptrs, h_col_ptrs.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        hip_colw2_on = true;
        planned_bytes += hip_colw2_bytes;
        std::fprintf(stderr, "[ncx] hip-colw2 (pool opt-in): %d/%d MoE layers (split per-layer, +%.2f GiB VRAM) enabled\n",
                     pool_col_layers_ok, n_moe, hip_colw2_bytes / 1073741824.0);
    }
#endif
    tier.ssd_reads = 0;
    tier.fetch_bytes = 0;
    const size_t n_moe_layers = total_experts / NEXP;
    tab_dirty.assign(n_moe_layers, 0);
    ev_promo.resize(n_moe_layers, nullptr);
    promo_pending.assign(n_moe_layers, 0);
    for (size_t sl = 0; sl < n_moe_layers; ++sl) CK(cudaEventCreateWithFlags(&ev_promo[sl], cudaEventDisableTiming));
    slot_promo_gen.assign((size_t)tier.nslots, 0);
    if (early_on && !peer) {
        d_tab_all = dalloc<ncx::ExpDesc>(total_experts);
        h_tab_all.assign(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        for (size_t sl = 0; sl < n_moe_layers; ++sl) tab_build_layer((int)sl);
        CK(cudaMemcpy(d_tab_all, h_tab_all.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    // Zero-sync Tier-1 direct-mapped pinned RAM: when 100% of experts fit in VRAM hot slots + device-mapped pinned RAM,
    // populate a static d_exp table so decode/verify (T<=8) runs with ZERO host ev_ids syncs and unlocks hipGraph capture!
    tier.direct_pin = false;
    if (acfg.direct_pin && !peer && cpu_threads <= 0 && !tier.pin_slices.empty() && !tier.pin_dev.empty()) {
        size_t n_vram = 0, n_pin = 0, n_miss = 0;
        std::vector<ncx::ExpDesc> dp_tab = tab;
        for (size_t g = 0; g < total_experts; ++g) {
            const int r = tier.res[g];
            if (r >= 0 && r < tier.nhot) {
                dp_tab[g].base = tier.d_pool + tier.slot_off[(size_t)r];
                ++n_vram;
            } else if (tier.pin_dev[g] != nullptr) {
                dp_tab[g].base = tier.pin_dev[g];
                ++n_pin;
            } else {
                ++n_miss;
            }
        }
        if (n_miss == 0) {
            d_exp = dalloc<ncx::ExpDesc>(total_experts, &bytes_experts);
            CK(cudaMemcpy(d_exp, dp_tab.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            tier.direct_pin = true;
            cpool.reset();
            std::fprintf(stderr, "[ncx] direct-mapped pinned RAM ON: %zu VRAM hot + %zu direct-PCIe pinned experts (0 host syncs, graphs unlocked for T<=%d)\n",
                         n_vram, n_pin, acfg.graph_max_t);
        } else {
            std::fprintf(stderr, "[ncx] direct-mapped pinned RAM skipped: %zu experts not in VRAM+pinned (vram=%zu, pin=%zu)\n", n_miss, n_vram, n_pin);
        }
    }
    if (peer) {
        std::fprintf(stderr, "[ncx] experts: PEER-POOL (%s), GPU%d %.2f GiB (%d experts) + GPU0 POOL %.2f GiB (%d hot + %d scratch%s) + pinned RAM %.2f GiB + pageable RAM %.2f GiB\n",
                     peer->p2p() ? "P2P" : "host-staged", peer_dev, peer->shard_bytes(1) / 1073741824.0, peer_expert_count,
                     pool_bytes / 1073741824.0, tier.nhot, tier.nscratch, pool_elastic ? ", elastic VMM" : "", tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0);
        return;
    }
#if !defined(STRATA_USE_HIP)
    // Task 15 (P16): Blackwell sm_120a OverlappedMoe async PCIe H2D overlap for POOL + mapped pinned-RAM builds.
    // Requires 100% of non-resident experts to live in mapped pinned RAM and uniform per-layer IQ2/IQ3 formats.
    {
        const char* ov_env = std::getenv("NCX_SM120_OVERLAP");
        const bool ov_req = ov_env ? (std::atoi(ov_env) != 0) : false;  // gated until A/B live proof on bwsmall
        if (ov_req && sm120_ready && pack.is_gguf && !tier.direct_pin && tier.pin_slices.size() == 1 &&
            tier.pin_slices[0].h != nullptr && tier.pin_slices[0].d != nullptr) {
            const int n_moe = (int)pack.moe_ids.size();
            std::vector<int> lc1((size_t)n_moe, -1), lc2((size_t)n_moe, -1);
            std::vector<uint32_t> lw2((size_t)n_moe, 0);
            std::vector<const float*> lbias((size_t)n_moe, nullptr);
            for (const auto& ly : L) {
                if (ly.ffn == 2 && ly.moe_slot >= 0 && ly.moe_slot < n_moe) lbias[(size_t)ly.moe_slot] = ly.router_bias;
            }
            int n_ov_layers = 0;
            for (int ms = 0; ms < n_moe; ++ms) {
                const auto& x0 = pack.experts[(size_t)ms * NEXP];
                if (!ncx::sm120::supports_iq_code(x0.c1) || !ncx::sm120::supports_iq_code(x0.c2)) continue;
                bool uniform = true;
                for (int e = 1; e < NEXP; ++e) {
                    const auto& xe = pack.experts[(size_t)ms * NEXP + (size_t)e];
                    if (xe.c1 != x0.c1 || xe.c2 != x0.c2 || xe.w2off != x0.w2off) { uniform = false; break; }
                }
                if (!uniform) continue;
                lc1[(size_t)ms] = x0.c1;
                lc2[(size_t)ms] = x0.c2;
                lw2[(size_t)ms] = x0.w2off;
                ++n_ov_layers;
            }
            size_t n_unpinned_miss = 0, n_vram = 0, n_ov_tot = 0;
            std::vector<const uint8_t*> res_ptrs(total_experts, nullptr);
            std::vector<const uint8_t*> host_ptrs(total_experts, nullptr);
            for (size_t g = 0; g < total_experts && n_ov_layers > 0; ++g) {
                const int ms = (int)(g / NEXP);
                if (lc1[(size_t)ms] < 0) continue;
                ++n_ov_tot;
                const int r = tier.res[g];
                if (r >= 0 && r < tier.nhot_active) {
                    res_ptrs[g] = tier.d_pool + tier.slot_off[(size_t)r];
                    ++n_vram;
                }
                if (const uint8_t* hp = tier.pin_host_ptr((int)g)) {
                    host_ptrs[g] = hp;
                } else if (res_ptrs[g] == nullptr) {
                    ++n_unpinned_miss;
                }
            }
            if (n_ov_layers > 0 && n_unpinned_miss == 0) {
                const double miss_frac = 1.0 - (double)n_vram / (double)std::max<size_t>(1, n_ov_tot);
                const double exp_misses = std::max(0.25, miss_frac * (double)TOPK);
                if (ncx::sm120::overlap_init(n_moe, lc1.data(), lc2.data(), lw2.data(),
                                             res_ptrs.data(), host_ptrs.data(), lbias.data(),
                                             tier.pin_slices[0].h, (size_t)tier.pin_slices[0].bytes, exp_misses, st)) {
                    sm120_overlap_on = true;
                    sm120_overlap_dirty = false;
                }
            } else if (ov_env && std::atoi(ov_env) != 0) {
                std::fprintf(stderr, "[ncx-sm120] Task 15 OverlappedMoe skipped (ov_layers=%d/%d, unpinned_misses=%zu)\n",
                             n_ov_layers, n_moe, n_unpinned_miss);
            }
        }
    }
#endif
    std::fprintf(stderr, "[ncx] experts: POOL %d exact-size hot slots + %d scratch x %.2f MiB (%.2f GiB VRAM%s), pinned RAM %.2f GiB, pageable RAM %.2f GiB, seeded %d hot experts in %.1fs\n", tier.nhot, tier.nscratch,
                 tier.slot_bytes / 1048576.0, pool_bytes / 1073741824.0, pool_elastic ? ", elastic VMM" : "", tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0, std::min(hot_slots, (int)order.size()),
                 now_s() - t0);
}

void Engine::shrink_hot_pool_for_kv(size_t want_free, const char* reason, int min_hot) {
    if (!pool_elastic || tier.nhot_active <= 0) return;
    const int floor_nh = min_hot > 0 ? std::min(tier.nhot_active, min_hot) : 0;
    if (min_hot > 0 && tier.nhot_active <= floor_nh) return;
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (nxt) nxt_w->run([this] { nxt->reset(); });
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    const int old_nhot = tier.nhot_active;
    const size_t scratch_end = (size_t)tier.nscratch * tier.slot_bytes;
    // PoolArena trims in whole mapped chunks (up to 64 MiB on HIP / 16 MiB coarse on CUDA): evict past
    // enough chunk boundaries so trim_to() always frees >= want_free instead of 0.000 GiB (#12601),
    // while honoring min_hot soft floor for batching (#11742).
    const size_t max_keep_end = pool_arena.keep_limit_for_free(want_free);
    int nh = tier.nhot_active;
    while (nh > floor_nh) {
        const size_t cur_end = tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1];
        if (cur_end <= max_keep_end) break;
        --nh;
        const int g = tier.slot_g[(size_t)nh];
        if (g >= 0) {
            tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)nh] = -1;
            tier.last[(size_t)nh] = 0;
            tab_dirty[(size_t)(g / NEXP)] = 1;
        }
    }
    const size_t new_end = nh > 0 ? (tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1]) : scratch_end;
    size_t freed = pool_arena.trim_to(new_end);
    if (min_hot <= 0 && freed < want_free) {
        while (nh > 0) {
            --nh;
            const int g = tier.slot_g[(size_t)nh];
            if (g >= 0) {
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)nh] = -1;
                tier.last[(size_t)nh] = 0;
                tab_dirty[(size_t)(g / NEXP)] = 1;
            }
        }
        freed += pool_arena.trim_to(scratch_end);
    }
    tier.nhot_active = nh;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    if (nh < old_nhot) {
        if (sm120_overlap_on) sm120_overlap_dirty = true;
        std::fprintf(stderr, "[kv] elastic pool shrink: hot slots %d -> %d (freed %.3f GiB VRAM for %s)\n",
                     old_nhot, nh, freed / 1073741824.0, reason ? reason : "KV growth");
    }
}

static constexpr size_t KV_HEADROOM = 128ull << 20;

void Engine::restore_hot_pool_after_kv(size_t target_bytes) {
    if (!pool_elastic || tier.nhot_active >= tier.nhot) return;
    size_t target = target_bytes > 0 ? std::min(target_bytes, pool_arena.reserved_bytes()) : pool_arena.reserved_bytes();
    if (batch_slots > 1) {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (fb <= KV_HEADROOM) return;
        const size_t gran = pool_arena.granule();
        target = std::min(target, pool_arena.mapped_bytes() + (fb - KV_HEADROOM) / gran * gran);
    }
    const size_t mapped = (target > pool_arena.mapped_bytes()) ? pool_arena.grow_to(target) : pool_arena.mapped_bytes();
    int nh = tier.nhot_active;
    while (nh < tier.nhot && tier.slot_off[(size_t)nh] + tier.slot_cap[(size_t)nh] <= mapped) ++nh;
    if (nh > tier.nhot_active) {
        std::fprintf(stderr, "[kv] elastic pool restore: hot slots %d -> %d (pool mapped %.2f GiB)\n",
                     tier.nhot_active, nh, mapped / 1073741824.0);
        tier.nhot_active = nh;
        vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
        if (sm120_overlap_on) sm120_overlap_dirty = true;
    }
}

