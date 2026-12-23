// ncx: ncx_main_part06.cuh - part 06 of the ncx_main split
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
                    // sp-itl: a fast link no longer switches the CPU experts off by itself: the CPU path is timed against the copy path once the pinned RAM tier exists (below)
                    if (fast_link && !(std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0)) cpu_calib = true;
                    else if (fast_link) thr = 0;
                    else cpu_admit = 2;  // slow link: promote an expert into VRAM after the 2nd CPU-served miss (3 -> 2: +4% 5060 Ti, +5% 4070 Ti)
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
            const size_t cpu_t = (size_t)std::max(1, std::min(Tmax, 8));  // CPU experts only run on decode_like (T <= 8): saves ~60 MiB VRAM vs sizing to Tmax=2048
            cpool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
            h_lat.assign(cpu_t * LAT, 0);
            h_zf.assign(cpu_t * LAT, 0.f);
            h_ycpu.assign(cpu_t * TOPK * LAT, 0.f);
#if defined(STRATA_USE_HIP)
            // pageable cudaMemcpyAsync is synchronous on HIP: the host would drain the stream at every CPU-expert copy. Pin the vectors (they are never resized).
            (void)cudaHostRegister(h_lat.data(), h_lat.size() * 2, cudaHostRegisterPortable);
            (void)cudaHostRegister(h_ycpu.data(), h_ycpu.size() * 4, cudaHostRegisterPortable);
#endif
            d_ycpu = dalloc<float>(cpu_t * TOPK * LAT);
            d_cpidx = dalloc<int>(cpu_t * TOPK);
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
    // pinned host copy of the hottest non-resident slabs (RAM tier); overflow fills ordinary pageable RAM before falling back to PACK/SSD
    // When CPU vision is loaded, reserve extra host RAM headroom (~3 GiB) for image decode/encoding buffers (#10739).
    const double keep_gib = std::getenv("NCX_RAM_KEEP_GIB") ? std::atof(std::getenv("NCX_RAM_KEEP_GIB")) : (vision_loaded_cpu ? 5.0 : 2.0);
    {
        double ram_budget_gib = ram_gib;
        if (ram_budget_gib < 0) {
            const double avail_gib = ncx_host_avail_bytes() / 1073741824.0;
            // owner policy 12-19: "Full performance" keeps 2 GiB of RAM free (the host passes --ram-gib itself for "Leave room for my work", 20% of RAM free)
            ram_budget_gib = std::max(0.0, avail_gib - keep_gib);
#if defined(_WIN32)
            // Windows APU (Strix Halo, 890M): the GPU memory IS system RAM, a pinned tier next to the GPU's own share would starve the machine (it hung once).
            // Auto = no pinned tier there (the old behaviour); an explicit --ram-gib still wins.
            if (arch.integrated && !std::getenv("NCX_UMA_RAM_TIER")) ram_budget_gib = 0;
            // Discrete Windows hosts: try up to 22 GiB on 64 GB+ hosts (the 4-step backoff below handles any WDDM pin ceiling safely),
            // else cap at 14 GiB and let auto pageable overflow hold the rest.
            else {
                const double win_pin_cap = avail_gib >= 36.0 ? 22.0 : 14.0;
                if (ram_budget_gib > win_pin_cap) ram_budget_gib = win_pin_cap;
            }
#elif defined(STRATA_USE_HIP)
            // Linux AMDGPU/TTM limits total pinned GTT pages via /sys/module/ttm/parameters/pages_limit (4 KiB pages).
            // Cap auto pinned RAM to 85% of that limit so hipHostMalloc never stalls on Linux AMD hosts (overflow uses pageable RAM).
            {
                std::ifstream tf("/sys/module/ttm/parameters/pages_limit");
                uint64_t pages = 0;
                if (tf >> pages && pages > 0 && pages < (1ull << 48)) {
                    const double ttm_cap_gib = 0.85 * (double)pages * 4096.0 / 1073741824.0;
                    if (ram_budget_gib > ttm_cap_gib) {
                        std::fprintf(stderr, "[ncx] Linux HIP TTM pages_limit: capping auto pinned RAM %.2f -> %.2f GiB\n", ram_budget_gib, ttm_cap_gib);
                        ram_budget_gib = ttm_cap_gib;
                    }
                }
            }
#endif
        }
        uint64_t budget = (uint64_t)(ram_budget_gib * 1073741824.0);
        if (budget > 0) {
            // Back off cleanly if cudaHostAlloc / cudaMallocHost fails at the initial budget (e.g. OS pin ceiling / RLIMIT_MEMLOCK).
            uint8_t* pin = nullptr;
            bool pin_mapped = false;
            std::vector<int> pinned;
            std::vector<int64_t> offsets;
            uint64_t off = 0;
            for (int attempt = 0; attempt < 4 && budget >= (1ull << 30); ++attempt) {
                offsets.assign(total_experts, -1);
                pinned.clear();
                off = 0;
                for (int g : ram_order) {
                    if (off + pack.experts[(size_t)g].bytes > budget) break;
                    offsets[(size_t)g] = (int64_t)off;
                    off += pack.experts[(size_t)g].bytes;
                    pinned.push_back(g);
                }
                if (off == 0) break;
                cudaError_t alloc_rc = cudaHostAlloc((void**)&pin, (size_t)off, cudaHostAllocMapped);
                if (alloc_rc == cudaSuccess) { pin_mapped = true; break; }
                (void)cudaGetLastError();
                pin = nullptr;
                alloc_rc = cudaMallocHost(&pin, (size_t)off);
                if (alloc_rc == cudaSuccess) { pin_mapped = false; break; }
                if (pin) { (void)cudaFreeHost(pin); pin = nullptr; }
                (void)cudaGetLastError();
                std::fprintf(stderr, "[ncx] pinned RAM tier: %.2f GiB allocation failed (%s); backing off\n",
                             off / 1073741824.0, cudaGetErrorString(alloc_rc));
                budget = (off * 3) / 4;
            }
            if (!pin) {
                std::fprintf(stderr, "[ncx] pinned RAM tier: unavailable; experts remain on pageable/PACK\n");
            } else {
                std::atomic<bool> read_ok{true};
                const int nth = 16;
                std::vector<std::thread> th;
                th.reserve(nth);
                for (int t = 0; t < nth; ++t)
                    th.emplace_back([&, t]() {
                        for (size_t i = (size_t)t; i < pinned.size(); i += nth) {
                            if (!read_ok.load(std::memory_order_relaxed)) break;
                            const int g = pinned[i];
                            const ncx::Expert& x = pack.experts[(size_t)g];
                            if (!pack.pread_expert(x, pin + offsets[(size_t)g])) {
                                read_ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                        }
                    });
                for (auto& x : th) x.join();
                if (!read_ok.load()) {
                    (void)cudaFreeHost(pin);
                    std::fprintf(stderr, "[ncx] pinned RAM tier: pack read failed; its experts remain on PACK/pageable\n");
                } else {
                    tier.h_pin = pin;
                    tier.pin_off.swap(offsets);
                    tier.pin_bytes = off;
                    tier.d_pin_dev = nullptr;
                    if (pin_mapped) {
                        void* dptr = nullptr;
                        if (cudaHostGetDevicePointer(&dptr, pin, 0) == cudaSuccess && dptr != nullptr) {
                            tier.d_pin_dev = reinterpret_cast<uint8_t*>(dptr);
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                }
            }
        }
    }
    // Auto-sized ordinary-pageable overflow tier: fills remaining free host RAM whenever pinned RAM stops short of local experts,
    // eliminating Windows ~15 GiB pin ceilings and 32 GB RAM SSD cliffs. NCX_PAGEABLE_RAM_GIB=0 disables; explicit value overrides.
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
                const double avail_now_gib = ncx_host_avail_bytes() / 1073741824.0;
                const double pg_keep = std::getenv("NCX_RAM_KEEP_GIB") ? keep_gib : std::max(keep_gib, vision_loaded_cpu ? 6.0 : 4.0);
                pageable_gib = std::max(0.0, avail_now_gib - pg_keep);
                if (const char* tot = std::getenv("NCX_RAM_TOTAL_GIB")) {
                    const double cap_tot = std::atof(tot);
                    if (cap_tot >= 0.0 && std::isfinite(cap_tot))
                        pageable_gib = std::min(pageable_gib, std::max(0.0, cap_tot - tier.pin_bytes / 1073741824.0));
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
                        if (tier.pin_off[(size_t)g] >= 0) continue;  // no duplicate pinned/pageable homes
                        const uint32_t bytes = pack.experts[(size_t)g].bytes;
                        if (off + bytes > budget) break;
                        offsets[(size_t)g] = (int64_t)off;
                        off += bytes;
                        pageable.push_back(g);
                    }
                    if (off > 0) {
                        std::vector<uint8_t> data;
                        data.resize((size_t)off);
                        std::atomic<bool> read_ok{true};
                        const int nth = (int)std::min<size_t>(16, pageable.size());
                        std::vector<std::thread> th;
                        th.reserve((size_t)nth);
                        for (int t = 0; t < nth; ++t)
                            th.emplace_back([&, t]() {
                                for (size_t i = (size_t)t; i < pageable.size(); i += (size_t)nth) {
                                    if (!read_ok.load(std::memory_order_relaxed)) break;
                                    const int g = pageable[i];
                                    const ncx::Expert& x = pack.experts[(size_t)g];
                                    if (!pack.pread_expert(x, data.data() + offsets[(size_t)g])) {
                                        read_ok.store(false, std::memory_order_relaxed);
                                        break;
                                    }
                                }
                            });
                        for (auto& t : th) t.join();
                        if (!read_ok.load()) {
                            std::fprintf(stderr, "[ncx] pageable RAM tier: pack read failed; all of its experts remain on PACK\n");
                        } else {
                            tier.pageable_off.swap(offsets);
                            tier.h_pageable.swap(data);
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
                if (tier.pin_off[(size_t)order[i]] >= 0 && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
            if ((int)pick.size() >= NJ) {
                std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
                for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
                std::vector<double> ts3, ts1;
                double bytes = 0;
                for (int rep = 0; rep < 24; ++rep) {
                    std::vector<ncx::NcxCpuExpertJob> js;
                    bytes = 0;
                    for (int k = 0; k < NJ; ++k) {
                        const int g = pick[(size_t)((rep * NJ + k) % (int)pick.size())];
                        ncx::NcxCpuExpertJob j;
                        j.slab = tier.h_pin + tier.pin_off[(size_t)g];
                        j.w2off = h_tab_meta[(size_t)g].w2off;
                        j.c1 = h_tab_meta[(size_t)g].c1;
                        j.c2 = h_tab_meta[(size_t)g].c2;
                        j.flags = h_tab_meta[(size_t)g].flags;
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
                    if (rep >= 8) { ts3.push_back(dt3); ts1.push_back(dt1); }
                }
                std::sort(ts3.begin(), ts3.end());
                std::sort(ts1.begin(), ts1.end());
                const double t_cpu3 = ts3[ts3.size() / 2];
                const double t_cpu1 = ts1[ts1.size() / 2];
                const double t_copy3 = bytes / (link_gbs * 1e9);
                const bool fast_cpu = t_cpu3 <= cpu_calib_ratio * t_copy3;
                cpu_max_pageable = 4;
                cpu_max_pinned = fast_cpu ? 4 : 0;
                promo_budget = 2;
                std::fprintf(stderr, "[ncx] CPU expert timing: 1 job %.0f us, %d jobs %.0f us vs %d slab copies %.0f us (%.1f MiB at %.1f GB/s): split cpu_max_pinned=%d cpu_max_pageable=%d\n",
                             1e6 * t_cpu1, NJ, 1e6 * t_cpu3, NJ, 1e6 * t_copy3, bytes / 1048576.0, link_gbs, cpu_max_pinned, cpu_max_pageable);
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
        }
    }
    // seed the hot slots (everything but the scratch region) in descending prior order
    {
        const char* kh = std::getenv("NCX_KEEP_HOMELESS");
        keep_homeless = kh ? (std::atoi(kh) != 0)
                           : (!peer && (tier.pin_bytes + tier.pageable_bytes < n4_local) && tier.nhot > 64);
    }
    const int hot_slots = tier.nhot;
    for (int s = 0; s < hot_slots && s < (int)order.size(); ++s) {
        fetch_expert(order[(size_t)s], s);
        tier.res[(size_t)order[(size_t)s]] = s;
        tier.slot_g[(size_t)s] = order[(size_t)s];
        tier.last[(size_t)s] = 1;
#if defined(STRATA_USE_HIP)
        // Windows WDDM / RDNA2 (#10343): flush the seeding queue every 64 slabs so thousands of queued H2D copies never trip WDDM TDR / ULF.
        if ((s & 63) == 63) CK(cudaStreamSynchronize(st));
#endif
    }
    CK(cudaStreamSynchronize(st));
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
    if (acfg.direct_pin && !peer && cpu_threads <= 0 && tier.d_pin_dev != nullptr && !tier.pin_off.empty()) {
        size_t n_vram = 0, n_pin = 0, n_miss = 0;
        std::vector<ncx::ExpDesc> dp_tab = tab;
        for (size_t g = 0; g < total_experts; ++g) {
            const int r = tier.res[g];
            if (r >= 0 && r < tier.nhot) {
                dp_tab[g].base = tier.d_pool + tier.slot_off[(size_t)r];
                ++n_vram;
            } else if (tier.pin_off[g] >= 0) {
                dp_tab[g].base = tier.d_pin_dev + tier.pin_off[g];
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
    std::fprintf(stderr, "[ncx] experts: POOL %d exact-size hot slots + %d scratch x %.2f MiB (%.2f GiB VRAM%s), pinned RAM %.2f GiB, pageable RAM %.2f GiB, seeded %d hot experts in %.1fs\n", tier.nhot, tier.nscratch,
                 tier.slot_bytes / 1048576.0, pool_bytes / 1073741824.0, pool_elastic ? ", elastic VMM" : "", tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0, std::min(hot_slots, (int)order.size()),
                 now_s() - t0);
}

void Engine::shrink_hot_pool_for_kv(size_t want_free) {
    if (!pool_elastic || tier.nhot_active <= 0) return;
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    const int old_nhot = tier.nhot_active;
    const size_t old_mapped = pool_arena.mapped_bytes();
    const size_t scratch_end = (size_t)tier.nscratch * tier.slot_bytes;
    const int min_keep = std::min(tier.nhot_active, 2);
    int nh = tier.nhot_active;
    while (nh > min_keep) {
        const size_t cur_end = tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1];
        if (old_mapped > cur_end && old_mapped - cur_end >= want_free) break;
        --nh;
        const int g = tier.slot_g[(size_t)nh];
        if (g >= 0) {
            tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)nh] = -1;
            tier.last[(size_t)nh] = 0;
            tab_dirty[(size_t)(g / NEXP)] = 1;
        }
    }
    size_t new_end = nh > 0 ? (tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1]) : scratch_end;
    if (old_mapped <= new_end || old_mapped - new_end < want_free) {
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
        new_end = scratch_end;
    }
    tier.nhot_active = nh;
    const size_t freed = pool_arena.trim_to(new_end);
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    if (nh < old_nhot) {
        std::fprintf(stderr, "[kv] elastic pool shrink: hot slots %d -> %d (freed %.3f GiB VRAM for KV growth)\n",
                     old_nhot, nh, freed / 1073741824.0);
    }
}

void Engine::restore_hot_pool_after_kv() {
    if (!pool_elastic || tier.nhot_active >= tier.nhot) return;
    const size_t mapped = pool_arena.grow_to(pool_arena.reserved_bytes());
    int nh = tier.nhot_active;
    while (nh < tier.nhot && tier.slot_off[(size_t)nh] + tier.slot_cap[(size_t)nh] <= mapped) ++nh;
    if (nh > tier.nhot_active) {
        std::fprintf(stderr, "[kv] elastic pool restore: hot slots %d -> %d (pool mapped %.2f GiB)\n",
                     tier.nhot_active, nh, mapped / 1073741824.0);
        tier.nhot_active = nh;
    }
}

bool Engine::ensure_kv_for(int tokens) {
    if (!kv_elastic) return true;
    const size_t need_kv = kv_arena.bytes_needed((size_t)tokens);
    if (need_kv > 0) {
        const size_t margin = 128ull << 20;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (fb < need_kv + margin && r4_extra_active) {
            evict_r4_extra();
            ncx_mem_info(&fb, &tb);
        }
        if (fb < need_kv + margin && pool_elastic && !pp_on) {
            shrink_hot_pool_for_kv(need_kv + margin - fb);
        }
        if (!kv_arena.ensure((size_t)tokens)) {
            if (r4_extra_active) {
                evict_r4_extra();
                if (kv_arena.ensure((size_t)tokens)) goto kv_ok_done;
            }
            if (pool_elastic && !pp_on) {
                shrink_hot_pool_for_kv(need_kv + (256ull << 20));
                if (!kv_arena.ensure((size_t)tokens)) return false;
            } else {
                return false;
            }
        }
    kv_ok_done:;
    }
    const size_t m = kv_arena.mapped_bytes();
    if (m >= kv_logged + (128ull << 20) || (kv_logged == 0 && m > 0)) {
        kv_logged = m;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        std::fprintf(stderr, "[kv] pos %d: mapped %.3f GiB of %.2f GiB reserved; device used %.2f GiB\n", tokens, m / 1073741824.0,
                     kv_arena.reserved_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
    }
    return true;
}

// sp-pp-pool + Milestone 1: borrow the row scratch + layer-major super-batch buffers + static ExpDesc staging plan
// from the coldest hot expert slots. Returns the per-chunk size C (Tmax when borrow is not possible / not useful).
int Engine::pp_begin(int n_tokens, int tmax) {
    if (pp_on) return pp_T;
    if (kv_elastic && pos + n_tokens <= max_ctx) {
        if (!ensure_kv_for(pos + n_tokens)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + n_tokens); std::exit(5); }
    }
    if (std::getenv("NCX_PP_CHUNK") && pp_max <= 0) return tmax;
    if (!std::getenv("NCX_PP_CHUNK") && (double)arch.vram_bytes < 7.5 * 1073741824.0) return tmax;
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
    if (n_tokens <= tmax && pp_max <= tmax) return tmax;
    if (n_tokens < 2048 && n_tokens <= tmax) return tmax;
    const bool small_vram = (double)arch.vram_bytes < 10.5 * 1073741824.0;
    const double frac = std::getenv("NCX_PP_FRAC") ? std::atof(std::getenv("NCX_PP_FRAC")) : (small_vram ? 0.78 : 0.8);
    const size_t hot_base = tier.slot_off[0];
    const size_t hot_end = tier.slot_off[(size_t)tier.nhot_active - 1] + tier.slot_cap[(size_t)tier.nhot_active - 1];
    const size_t hot_span = hot_end > hot_base ? hot_end - hot_base : 0;
    const int default_stage = small_vram ? std::min(16, std::max(8, tier.nhot_active / 24)) : 64;
    const int stage_n = std::getenv("NCX_PP_STAGE") ? std::atoi(std::getenv("NCX_PP_STAGE")) : default_stage;
    const size_t extra = (size_t)std::max(0, stage_n) * tier.slot_bytes;
    int T = std::min(std::max(pp_max, tmax), n_tokens);
    // Align chunk size T to multiple of 64 when > tmax
    if (T > tmax && T < n_tokens) T = std::max(tmax, T & ~63);
    size_t row_need = 0;
    pp_saved.clear();
    row_ptrs([&](auto& q) { pp_saved.push_back((void*)q); });
    pp_aliasing = true;
    for (;;) {
        dmode = 1; arena_used = 0;
        alloc_row_scratch((size_t)T);
        dmode = 0;
        row_need = arena_used + 512;
        if ((double)(row_need + extra) <= frac * (double)hot_span || T <= tmax) break;
        T = std::max(tmax, (T * 3 / 4) & ~63);
    }
    pp_aliasing = false;
    { size_t i = 0; row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; }); }
    if ((double)(row_need + extra) > frac * (double)hot_span) return tmax;

    // Layer-major multi-chunk super-batch sizing (S = 1..max_S chunks of T tokens)
    const bool lm_env = !std::getenv("NCX_PP_LM") || std::atoi(std::getenv("NCX_PP_LM")) != 0;
    const size_t n_moe = pack.moe_ids.size();
    const int nscr_total = tier.nscratch + std::max(0, stage_n);
    const int pf_half_est = std::max(1, nscr_total / 2);
    const size_t max_stg_groups = n_moe * (size_t)((NEXP + pf_half_est - 1) / pf_half_est);
    const size_t tab_need = (n_moe + max_stg_groups) * (size_t)NEXP * sizeof(ncx::ExpDesc) + 4096;
    const size_t per_tok_lm = (size_t)R * H * 4 + (size_t)LAT * 2 + (size_t)LAT * 4 + (size_t)TOPK * 4 + (size_t)TOPK * 4;
    const size_t zacc_s1_need = (size_t)T * LAT * 4 + 256;

    int super_T = T;
    if (lm_env && n_tokens > T) {
        const double hot_gib = (double)hot_span / 1073741824.0;
        int default_cap = (hot_gib >= 18.0) ? 65536 : (hot_gib >= 10.0 ? 32768 : 16384);
        if (const char* v = std::getenv("NCX_PP_LM_MAX")) default_cap = std::max(T, std::atoi(v));
        const double lm_frac = std::getenv("NCX_PP_LM_FRAC") ? std::atof(std::getenv("NCX_PP_LM_FRAC")) : 0.35;
        const size_t max_borrow = (size_t)(std::min(frac, lm_frac) * (double)hot_span);
        int cand = std::min(n_tokens, default_cap);
        while (cand > T) {
            const size_t lm_bytes = (size_t)cand * per_tok_lm + 4096;
            if (row_need + extra + tab_need + lm_bytes <= max_borrow) { super_T = cand; break; }
            cand = std::max(T, ((cand / T) - 1) * T);
        }
    }
    const bool use_multi = (super_T > T);
    const size_t lm_need = use_multi ? ((size_t)super_T * per_tok_lm + 4096) : zacc_s1_need;
    const size_t need = row_need + extra + tab_need + lm_need;

    int k = tier.nhot_active - 1;
    while (k > 0 && hot_end - ((tier.slot_off[(size_t)k] + 255) & ~(size_t)255) < need) --k;
    const size_t start = (tier.slot_off[(size_t)k] + 255) & ~(size_t)255;
    if (hot_end - start < need) return tmax;

    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    pp_ev.clear();
    for (int s = k; s < tier.nhot_active; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) { pp_ev.push_back({s, g, tier.last[(size_t)s]}); tier.res[(size_t)g] = -1; tier.slot_g[(size_t)s] = -1; }
    }
    pp_evicted = tier.nhot_active - k;
    pp_old_nslots = tier.nslots;
    pp_old_nscratch = tier.nscratch;
    pp_borrow_start = start;
    pp_stg_used_hi = pp_old_nslots;
    for (int i = 0; i < std::max(0, stage_n); ++i) {
        tier.slot_off.push_back(start + (size_t)i * tier.slot_bytes);
        tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
        tier.slot_g.push_back(-1);
        tier.last.push_back(0);
        slot_promo_gen.push_back(0);
    }
