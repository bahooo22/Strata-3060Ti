// ncx: ncx_main_kv_pool.cuh - part 06 of the ncx_main split. shrink/restore hot pool for KV, ensure_kv_for, pp_begin
    const double keep_gib = std::getenv("NCX_RAM_KEEP_GIB") ? std::atof(std::getenv("NCX_RAM_KEEP_GIB")) : (vision_loaded_cpu ? 5.0 : 2.0);
    {
        double ram_budget_gib = ram_gib;
        if (ram_budget_gib < 0) {
            ncx_trim_working_set();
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
#endif
        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
        // Linux AMDGPU/TTM limits total pinned GTT/userptr pages via /sys/module/ttm/parameters/pages_limit (4 KiB pages).
        // Enforce 85% ceiling (reserving full streamed-KV host headroom when kv_stream_on) for both auto and explicit
        // --ram-gib so pinned experts + lazy host KV never oversubscribe TTM (#12264, #11606); overflow stays in pageable RAM.
        const char* no_ttm_env = std::getenv("NCX_NO_TTM_CAP");
        const bool no_ttm_cap = no_ttm_env != nullptr && no_ttm_env[0] != '\0' &&
            std::strcmp(no_ttm_env, "0") != 0 &&
            std::strcmp(no_ttm_env, "false") != 0 &&
            std::strcmp(no_ttm_env, "FALSE") != 0 &&
            std::strcmp(no_ttm_env, "False") != 0;
        if (ram_budget_gib > 0.0 && !no_ttm_cap) {
            std::ifstream tf("/sys/module/ttm/parameters/pages_limit");
            uint64_t pages = 0;
            if (tf >> pages && pages > 0 && pages < (1ull << 48)) {
                const double kv_headroom_gib = kv_stream_on
                    ? (8.0 * (double)max_ctx * (2.0 * (double)nc_kv_row_bytes(ATT_HD, kv_type) + 256.0) / 1073741824.0)
                    : 0.0;
                const double ttm_cap_gib = std::max(0.0, 0.85 * (double)pages * 4096.0 / 1073741824.0 - kv_headroom_gib);
                if (ram_budget_gib > ttm_cap_gib) {
                    std::fprintf(stderr, "[ncx] Linux HIP TTM pages_limit: capping pinned RAM %.2f -> %.2f GiB (kv headroom %.2f GiB; overflow -> pageable RAM)\n",
                                 ram_budget_gib, ttm_cap_gib, kv_headroom_gib);
                    ram_budget_gib = ttm_cap_gib;
                }
            }
        }
#endif
        uint64_t budget = (uint64_t)(ram_budget_gib * 1073741824.0);
        if (budget > 0) {
#if defined(STRATA_USE_HIP)
            const int pin_chunk_mb = std::getenv("NCX_PIN_CHUNK_MB") ? std::atoi(std::getenv("NCX_PIN_CHUNK_MB")) : (acfg.direct_pin ? 0 : 256);
            if (pin_chunk_mb > 0 && !acfg.direct_pin) {
                // Pipelined 256 MiB pinned-arena alloc + file-offset-sorted O_DIRECT read:
                // avoids monolithic ~20 GiB page-compaction spikes and overlaps hipHostMalloc with NVMe I/O.
                std::vector<int> pinned;
                pinned.reserve(total_experts);
                uint64_t sel_bytes = 0;
                for (int g : ram_order) {
                    const uint32_t b = pack.experts[(size_t)g].bytes;
                    if (sel_bytes + b > budget) break;
                    pinned.push_back(g);
                    sel_bytes += b;
                }
                std::sort(pinned.begin(), pinned.end(), [&](int a, int b) {
                    return pack.experts[(size_t)a].off < pack.experts[(size_t)b].off;
                });
                struct PinChunk {
                    std::vector<int> ids;
                    std::vector<int64_t> offs;
                    uint64_t bytes = 0;
                    uint8_t* ptr = nullptr;
                    bool alloc_ok = false;
                };
                const uint64_t chunk_cap = (uint64_t)pin_chunk_mb << 20;
                std::vector<PinChunk> chunks;
                for (int g : pinned) {
                    const uint32_t b = pack.experts[(size_t)g].bytes;
                    if (chunks.empty() || chunks.back().bytes + b > chunk_cap) chunks.emplace_back();
                    auto& ch = chunks.back();
                    ch.ids.push_back(g);
                    ch.offs.push_back((int64_t)ch.bytes);
                    ch.bytes += b;
                }
                const size_t nch = chunks.size();
                std::mutex qmu;
                std::condition_variable qcv;
                size_t alloc_done = 0;
                size_t read_done = 0;
                bool alloc_stop = false;
                std::thread alloc_th([&]() {
                    for (size_t ci = 0; ci < nch; ++ci) {
                        {
                            std::unique_lock<std::mutex> lk(qmu);
                            qcv.wait(lk, [&]() { return alloc_stop || (ci - read_done) < 3; });
                            if (alloc_stop) break;
                        }
                        uint8_t* p = nullptr;
                        cudaError_t rc = cudaHostAlloc((void**)&p, (size_t)chunks[ci].bytes, cudaHostAllocMapped);
                        if (rc != cudaSuccess) {
                            (void)cudaGetLastError();
                            p = nullptr;
                            rc = cudaMallocHost(&p, (size_t)chunks[ci].bytes);
                        }
                        if (rc != cudaSuccess || !p) {
                            if (p) { (void)cudaFreeHost(p); p = nullptr; }
                            (void)cudaGetLastError();
                            std::lock_guard<std::mutex> lk(qmu);
                            chunks[ci].alloc_ok = false;
                            alloc_done = ci + 1;
                            alloc_stop = true;
                            qcv.notify_all();
                            break;
                        }
                        {
                            std::lock_guard<std::mutex> lk(qmu);
                            chunks[ci].ptr = p;
                            chunks[ci].alloc_ok = true;
                            alloc_done = ci + 1;
                        }
                        qcv.notify_all();
                    }
                    std::lock_guard<std::mutex> lk(qmu);
                    alloc_done = nch;
                    qcv.notify_all();
                });
                std::vector<int64_t> local_off(total_experts, -1);
                tier.pin_ptrs.assign(total_experts, nullptr);
                tier.pin_off.assign(total_experts, -1);
                tier.pin_arenas.reserve(nch);
                uint64_t total_ok_bytes = 0;
                bool all_read_ok = true;
                for (size_t ci = 0; ci < nch; ++ci) {
                    {
                        std::unique_lock<std::mutex> lk(qmu);
                        qcv.wait(lk, [&]() { return alloc_done > ci; });
                    }
                    if (!chunks[ci].alloc_ok || !chunks[ci].ptr) break;
                    auto& ch = chunks[ci];
                    for (size_t j = 0; j < ch.ids.size(); ++j) local_off[(size_t)ch.ids[j]] = ch.offs[j];
                    const bool rok = pack.pread_experts_batch(ch.ids, ch.ptr, local_off);
                    for (int g : ch.ids) local_off[(size_t)g] = -1;
                    if (!rok) {
                        all_read_ok = false;
                        (void)cudaFreeHost(ch.ptr);
                        ch.ptr = nullptr;
                        std::lock_guard<std::mutex> lk(qmu);
                        alloc_stop = true;
                        qcv.notify_all();
                        break;
                    }
                    tier.pin_arenas.push_back(ch.ptr);
                    for (size_t j = 0; j < ch.ids.size(); ++j) {
                        const int g = ch.ids[j];
                        tier.pin_ptrs[(size_t)g] = ch.ptr + ch.offs[j];
                        tier.pin_off[(size_t)g] = 0;
                    }
                    total_ok_bytes += ch.bytes;
                    {
                        std::lock_guard<std::mutex> lk(qmu);
                        read_done = ci + 1;
                    }
                    qcv.notify_all();
                }
                {
                    std::lock_guard<std::mutex> lk(qmu);
                    alloc_stop = true;
                }
                qcv.notify_all();
                alloc_th.join();
                tier.pin_bytes = total_ok_bytes;
                tier.h_pin = nullptr;
                tier.d_pin_dev = nullptr;
                const double t_done = now_s();
                std::fprintf(stderr, "[ncx] pinned RAM tier: %.2f GiB pipelined (%zu x %d MiB arenas) in %.1fs (%.2f GB/s)%s\n",
                             total_ok_bytes / 1073741824.0, tier.pin_arenas.size(), pin_chunk_mb, t_done - t0,
                             (t_done > t0) ? (double)total_ok_bytes / ((t_done - t0) * 1e9) : 0.0,
                             all_read_ok ? "" : " [partial]");
            } else
#endif
            {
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
                // P27: sort disk reads by ascending file offset so NVMe/SSD read-ahead streams sequentially
                std::sort(pinned.begin(), pinned.end(), [&](int a, int b) {
                    return pack.experts[(size_t)a].off < pack.experts[(size_t)b].off;
                });
                std::atomic<bool> read_ok{true};
                std::atomic<size_t> next_idx{0};
                const int nth = (int)std::min<size_t>(16, pinned.size());
                std::vector<std::thread> th;
                th.reserve((size_t)nth);
                for (int t = 0; t < nth; ++t)
                    th.emplace_back([&]() {
                        while (read_ok.load(std::memory_order_relaxed)) {
                            const size_t i0 = next_idx.fetch_add(8, std::memory_order_relaxed);
                            if (i0 >= pinned.size()) break;
                            const size_t i1 = std::min(i0 + 8, pinned.size());
                            for (size_t i = i0; i < i1; ++i) {
                                const int g = pinned[i];
                                const ncx::Expert& x = pack.experts[(size_t)g];
                                if (!pack.pread_expert(x, pin + offsets[(size_t)g])) {
                                    read_ok.store(false, std::memory_order_relaxed);
                                    return;
                                }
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
                ncx_trim_working_set();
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
                                        if (!pack.pread_expert(x, data.data() + offsets[(size_t)g])) {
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
                    if (rep >= 12) { ts3.push_back(dt3); ts1.push_back(dt1); }
                }
                std::sort(ts3.begin(), ts3.end());
                std::sort(ts1.begin(), ts1.end());
                const double t_cpu3 = ts3[ts3.size() / 4];
                const double t_cpu1 = ts1[ts1.size() / 4];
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
        // Windows WDDM / RDNA2 (#10343): flush the seeding queue every 64 slabs so thousands of queued H2D copies never trip WDDM TDR / ULF.
        if ((s & 63) == 63) CK(cudaStreamSynchronize(st));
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
                    if (!tier.pin_off.empty() && tier.pin_off[(size_t)g] >= 0) {
                        CK(cudaMemcpyAsync(d_tmp, tier.h_pin + tier.pin_off[(size_t)g] + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, st));
                    } else if (!tier.pageable_off.empty() && tier.pageable_off[(size_t)g] >= 0) {
                        std::memcpy(hb, tier.h_pageable.data() + tier.pageable_off[(size_t)g] + x.w2off, x.w2_raw_bytes);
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
#if !defined(STRATA_USE_HIP)
    // Task 15 (P16): Blackwell sm_120a OverlappedMoe async PCIe H2D overlap for POOL + mapped pinned-RAM builds.
    // Requires 100% of non-resident experts to live in mapped pinned RAM and uniform per-layer IQ2/IQ3 formats.
    {
        const char* ov_env = std::getenv("NCX_SM120_OVERLAP");
        const bool ov_req = ov_env ? (std::atoi(ov_env) != 0) : false;  // gated until A/B live proof on bwsmall
        if (ov_req && sm120_ready && pack.is_gguf && !tier.direct_pin && tier.h_pin != nullptr &&
            tier.d_pin_dev != nullptr && !tier.pin_off.empty()) {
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
                if (tier.pin_off[g] >= 0) {
                    host_ptrs[g] = tier.h_pin + tier.pin_off[g];
                } else if (res_ptrs[g] == nullptr) {
                    ++n_unpinned_miss;
                }
            }
            if (n_ov_layers > 0 && n_unpinned_miss == 0) {
                const double miss_frac = 1.0 - (double)n_vram / (double)std::max<size_t>(1, n_ov_tot);
                const double exp_misses = std::max(0.25, miss_frac * (double)TOPK);
                if (ncx::sm120::overlap_init(n_moe, lc1.data(), lc2.data(), lw2.data(),
                                             res_ptrs.data(), host_ptrs.data(), lbias.data(),
                                             tier.h_pin, (size_t)tier.pin_bytes, exp_misses, st)) {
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

void Engine::shrink_hot_pool_for_kv(size_t want_free, const char* reason) {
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
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    const size_t freed = pool_arena.trim_to(new_end);
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    if (nh < old_nhot) {
        std::fprintf(stderr, "[kv] elastic pool shrink: hot slots %d -> %d (freed %.3f GiB VRAM for %s)\n",
                     old_nhot, nh, freed / 1073741824.0, reason ? reason : "KV growth");
    }
}

void Engine::restore_hot_pool_after_kv(size_t target_bytes) {
    if (!pool_elastic || tier.nhot_active >= tier.nhot) return;
    const size_t goal = target_bytes > 0 ? std::min(target_bytes, pool_arena.reserved_bytes()) : pool_arena.reserved_bytes();
    if (goal <= pool_arena.mapped_bytes()) return;
    const size_t mapped = pool_arena.grow_to(goal);
    int nh = tier.nhot_active;
    while (nh < tier.nhot && tier.slot_off[(size_t)nh] + tier.slot_cap[(size_t)nh] <= mapped) ++nh;
    if (nh > tier.nhot_active) {
        std::fprintf(stderr, "[kv] elastic pool restore: hot slots %d -> %d (pool mapped %.2f GiB)\n",
                     tier.nhot_active, nh, mapped / 1073741824.0);
        tier.nhot_active = nh;
        vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    }
}

bool Engine::vision_borrow_vram(size_t want_bytes, void** out_ptr, size_t* out_bytes) {
    if (out_ptr) *out_ptr = nullptr;
    if (out_bytes) *out_bytes = 0;
    if (arch.integrated || want_bytes == 0) return false;
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    if (fb >= want_bytes + (192ull << 20)) return false;
    if (tier.full || !tier.d_pool || tier.nhot_active <= 0) return false;
    if (pp_on) pp_end();
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    vis_ev.clear();
    const int old_nhot = tier.nhot_active;
    const size_t tail_end = tier.slot_off[(size_t)old_nhot - 1] + tier.slot_cap[(size_t)old_nhot - 1];
    const int min_keep = std::min(old_nhot, 2);
    int nh = old_nhot;
    size_t borrow_lo = tail_end;
    while (nh > min_keep) {
        --nh;
        const int g = tier.slot_g[(size_t)nh];
        if (g >= 0) {
            vis_ev.push_back(VisEvict{nh, g, tier.last[(size_t)nh]});
            tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)nh] = -1;
            tier.last[(size_t)nh] = 0;
            tab_dirty[(size_t)(g / NEXP)] = 1;
        }
        borrow_lo = tier.slot_off[(size_t)nh];
        if (tail_end > borrow_lo && tail_end - borrow_lo >= want_bytes + 256u) break;
    }
    if (tail_end <= borrow_lo || tail_end - borrow_lo < want_bytes + 256u) {
        while (nh > 0 && (tail_end <= borrow_lo || tail_end - borrow_lo < want_bytes + 256u)) {
            --nh;
            const int g = tier.slot_g[(size_t)nh];
            if (g >= 0) {
                vis_ev.push_back(VisEvict{nh, g, tier.last[(size_t)nh]});
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)nh] = -1;
                tier.last[(size_t)nh] = 0;
                tab_dirty[(size_t)(g / NEXP)] = 1;
            }
            borrow_lo = tier.slot_off[(size_t)nh];
        }
    }
    if (nh >= old_nhot || tail_end <= borrow_lo) {
        vis_ev.clear();
        return false;
    }
    vis_old_nhot = old_nhot;
    tier.nhot_active = nh;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    if (sm120_overlap_on) sm120_overlap_dirty = true;
    const uintptr_t raw_p = reinterpret_cast<uintptr_t>(tier.d_pool + borrow_lo);
    const uintptr_t aligned_p = (raw_p + 255u) & ~static_cast<uintptr_t>(255u);
    const uintptr_t end_p = reinterpret_cast<uintptr_t>(tier.d_pool + tail_end);
    const size_t avail = (end_p > aligned_p) ? static_cast<size_t>(end_p - aligned_p) : 0;
    if (out_ptr) *out_ptr = reinterpret_cast<void*>(aligned_p);
    if (out_bytes) *out_bytes = avail;
    std::fprintf(stderr, "[ncx] elastic vision in-place borrow: hot slots %d -> %d (lent %.0f MiB of expert pool, 0 VMM churn)\n",
                 old_nhot, nh, avail / 1048576.0);
    return true;
}

void Engine::vision_restore_vram() {
    if (vis_old_nhot <= tier.nhot_active && vis_ev.empty()) return;
    const double t0 = now_s();
    const int before = tier.nhot_active;
    if (vis_old_nhot > tier.nhot_active) tier.nhot_active = std::min(vis_old_nhot, tier.nhot);
    std::vector<int> r_gs, r_slots;
    r_gs.reserve(vis_ev.size());
    r_slots.reserve(vis_ev.size());
    for (const VisEvict& v : vis_ev) {
        if (v.slot >= 0 && v.slot < tier.nhot_active && v.g >= 0) {
            tier.res[(size_t)v.g] = v.slot;
            tier.slot_g[(size_t)v.slot] = v.g;
            tier.last[(size_t)v.slot] = v.last;
            tab_dirty[(size_t)(v.g / NEXP)] = 1;
            r_gs.push_back(v.g);
            r_slots.push_back(v.slot);
        }
    }
    const size_t fb = tier.fetch_bytes;
    if (!r_gs.empty()) {
        fetch_experts_batch(r_gs.data(), r_slots.data(), (int)r_gs.size(), stc);
        CK(cudaEventRecord(ev_copy, stc));
        CK(cudaStreamWaitEvent(st, ev_copy, 0));
        CK(cudaStreamSynchronize(stc));
    }
    tier.fetch_bytes = fb;
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (sm120_overlap_on) sm120_overlap_dirty = true;
    const size_t n_restored = r_gs.size();
    vis_ev.clear();
    vis_old_nhot = 0;
    std::fprintf(stderr, "[ncx] elastic vision restore: hot slots %d -> %d (re-seeded %zu experts from Host RAM in %.1f ms)\n",
                 before, tier.nhot_active, n_restored, (now_s() - t0) * 1000.0);
}

bool Engine::encode_image_elastic(NcxVision& vis, const float* chw, int h, int w, std::vector<uint16_t>& out, int& gh, int& gw,
                                  std::string& err, const std::function<bool()>& cancel_fn, VisionElasticScope* batch_scope) {
    if (!vis.on_gpu()) {
        return vis.encode(chw, h, w, out, gh, gw, err, cancel_fn);
    }
    VisionElasticScope local_scope(*this, vis);
    VisionElasticScope& sc = batch_scope ? *batch_scope : local_scope;
    const bool ondemand = vis.is_ondemand_gpu() && !vis.is_warm_keep();
    if (!sc.entered) {
        sc.entered = true;
        sc.prev_mapped = pool_elastic ? pool_arena.mapped_bytes() : 0;
        sc.borrowed_inplace = false;
        sc.borrowed_vmm = false;
    }

    const size_t est_w = (ondemand && vis.vram_bytes() == 0) ? vis.estimated_weight_bytes() : 0;
    const size_t need_act = vis.scratch_bytes_for(h, w);
    const size_t held_act = vis.scratch_bytes_held();
    const size_t margin = ondemand ? (256ull << 20) : (128ull << 20);
    const size_t need_extra = est_w + (need_act > held_act ? (need_act - held_act) : 0);

    if (need_extra > 0) {
        if (held_act > 0 && need_act > held_act) vis.release_scratch();
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (fb < need_extra + margin) {
            // Prefer zero-VMM-churn in-place expert-pool tail borrow when weights aren't loaded yet
            // (works on BOTH CUDA and non-VMM AMD HIP, and re-seeds evicted tail experts from Host RAM on restore).
            if (ondemand && vis.vram_bytes() == 0 && !sc.borrowed_inplace && !sc.borrowed_vmm && !tier.full && tier.d_pool && tier.nhot_active > 0) {
                void* vis_arena_ptr = nullptr;
                size_t vis_arena_bytes = 0;
                const size_t want_arena = vis.estimated_weight_bytes() + std::max(need_act, (size_t)(512ull << 20));
                if (vision_borrow_vram(want_arena, &vis_arena_ptr, &vis_arena_bytes) && vis_arena_ptr && vis_arena_bytes > 0) {
                    vis.set_borrow_arena(vis_arena_ptr, vis_arena_bytes);
                    sc.borrowed_inplace = true;
                }
            }
            if (!sc.borrowed_inplace && pool_elastic && !pp_on) {
                shrink_hot_pool_for_kv(need_extra + margin - fb, ondemand ? "Dynamic Elastic GPU vision" : "GPU vision");
                if (pool_arena.mapped_bytes() < sc.prev_mapped) sc.borrowed_vmm = true;
            }
        }
    }

    if (ondemand && vis.vram_bytes() == 0) {
        if (!vis.ensure_gpu_loaded(err)) {
            const bool oom = err.find("out of memory") != std::string::npos;
            if (sc.borrowed_inplace) {
                vis.unload_gpu();
                vision_restore_vram();
                sc.borrowed_inplace = false;
            }
            if (oom && pool_elastic && !pp_on) {
                size_t fb = 0, tb = 0;
                ncx_mem_info(&fb, &tb);
                const size_t want_w = vis.estimated_weight_bytes() + (512ull << 20);
                const size_t before = pool_arena.mapped_bytes();
                shrink_hot_pool_for_kv(fb < want_w ? (want_w - fb) : (512ull << 20), "Dynamic Elastic GPU vision weights retry");
                if (pool_arena.mapped_bytes() < sc.prev_mapped) sc.borrowed_vmm = true;
                if (pool_arena.mapped_bytes() < before) {
                    err.clear();
                    (void)vis.ensure_gpu_loaded(err);
                }
            }
            if (vis.vram_bytes() == 0) {
                const bool no_cpu_fb = std::getenv("NCX_VISION_NO_CPU_FALLBACK") && std::atoi(std::getenv("NCX_VISION_NO_CPU_FALLBACK")) != 0;
                vis.unload_gpu();
                if (sc.borrowed_vmm) {
                    restore_hot_pool_after_kv(sc.prev_mapped);
                    sc.borrowed_vmm = false;
                }
                if (!no_cpu_fb) {
                    std::fprintf(stderr, "[ncx] Dynamic Elastic GPU vision could not fit (%s); using CPU fallback (70%% cap) for %dx%d\n",
                                 err.c_str(), w, h);
                    std::string cerr;
                    const bool ok = vis.encode_cpu_fallback(chw, h, w, out, gh, gw, cerr, cancel_fn);
                    if (!ok) err = cerr;
                    else err.clear();
                    return ok;
                }
                return false;
            }
        }
    }

    if (vis.encode(chw, h, w, out, gh, gw, err, cancel_fn)) {
        const size_t cur_v = vis.vram_bytes();
        if (cur_v > sc.peak_vram_bytes) sc.peak_vram_bytes = cur_v;
        return true;
    }

    if (err != "cancelled" && err.find("out of memory") != std::string::npos && pool_elastic && !pp_on && !sc.borrowed_inplace) {
        vis.release_scratch();
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        const size_t extra = (need_act > 0 ? need_act : (512ull << 20)) + (256ull << 20);
        const size_t want = fb < extra ? (extra - fb) : (256ull << 20);
        const size_t before_retry = pool_arena.mapped_bytes();
        shrink_hot_pool_for_kv(want, "Dynamic Elastic GPU vision retry");
        if (pool_arena.mapped_bytes() < sc.prev_mapped) sc.borrowed_vmm = true;
        if (pool_arena.mapped_bytes() < before_retry) {
            err.clear();
            if (vis.encode(chw, h, w, out, gh, gw, err, cancel_fn)) {
                const size_t cur_v = vis.vram_bytes();
                if (cur_v > sc.peak_vram_bytes) sc.peak_vram_bytes = cur_v;
                return true;
            }
        }
    }
    return false;
}
bool Engine::ensure_kv_for(int tokens) {
    if (!kv_elastic) return true;
    // Small margin covers split-KV / indexer tile alignment past the last valid position without overshooting max_ctx.
    const size_t eff_tokens = (size_t)std::min(max_ctx, tokens + 256);
    const size_t need_kv = kv_arena.bytes_needed(eff_tokens);
    if (need_kv > 0) {
#if defined(STRATA_USE_HIP)
        const size_t margin = 256ull << 20;  // AMDKFD VMM page-table + BO headroom
#else
        const size_t margin = 128ull << 20;
#endif
        const bool force_borrow = std::getenv("NCX_KV_GROW_FORCE_BORROW") != nullptr &&
                                  std::atoi(std::getenv("NCX_KV_GROW_FORCE_BORROW")) != 0;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (fb < need_kv + margin && r4_extra_active) {
            evict_r4_extra();
            ncx_mem_info(&fb, &tb);
        }
#if defined(STRATA_USE_HIP)
        if (fb < need_kv + margin && hip_colw2_on) {
            evict_hip_colw2();
            ncx_mem_info(&fb, &tb);
        }
#endif
        const int old_nhot = tier.nhot_active;
        const size_t gran = pool_elastic ? pool_arena.granule() : 0;
        const size_t scratch_end = (size_t)tier.nscratch * tier.slot_bytes;
        const size_t before_borrowed = kv_arena.borrowed_chunks();
        // When PoolArena uses uniform coarse chunks (e.g. HIP 64 MiB BOs) and cannot hand off 2 MiB handles directly,
        // proactively trim tail chunks before kv_arena.ensure_with() so hipMemCreate/cuMemCreate never hits mid-loop OOM.
        if (pool_elastic && !pp_on && !pool_arena.can_take_chunk(scratch_end) && fb < need_kv + margin) {
            const size_t deficit = (need_kv + margin) - fb + pool_arena.chunk_size();
            shrink_hot_pool_for_kv(deficit);
            ncx_mem_info(&fb, &tb);
        }
        bool streams_synced = false;
        size_t fb_rem = fb;
        auto take_from_pool = [&]() -> ncx::KvArena::Handle {
            if (!pool_elastic || pp_on || gran == 0) return ncx::KvArena::Handle{};
            if (!force_borrow && fb_rem >= gran + margin) {
                fb_rem -= gran;
                return ncx::KvArena::Handle{};
            }
            if (!pool_arena.can_take_chunk(scratch_end)) return ncx::KvArena::Handle{};
            const size_t cur_mapped = pool_arena.mapped_bytes();
            if (cur_mapped < scratch_end + gran) return ncx::KvArena::Handle{};
            if (!streams_synced) {
                CK(cudaStreamSynchronize(st));
                if (st2) CK(cudaStreamSynchronize(st2));
                if (st3) CK(cudaStreamSynchronize(st3));
                if (stc) CK(cudaStreamSynchronize(stc));
                std::fill(promo_pending.begin(), promo_pending.end(), 0);
                streams_synced = true;
            }
            const size_t new_mapped = cur_mapped - gran;
            // Evict any tail hot slots whose byte span extends into the chunk about to transfer.
            int nh = tier.nhot_active;
            while (nh > 0 && tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1] > new_mapped) {
                --nh;
                const int g = tier.slot_g[(size_t)nh];
                if (g >= 0) {
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)nh] = -1;
                    tier.last[(size_t)nh] = 0;
                    tab_dirty[(size_t)(g / NEXP)] = 1;
                }
            }
            tier.nhot_active = nh;
            return pool_arena.take_chunk(scratch_end);
        };

        bool ok = kv_arena.ensure_with(eff_tokens, take_from_pool);
        if (!ok && r4_extra_active) {
            evict_r4_extra();
            ok = kv_arena.ensure_with(eff_tokens, take_from_pool);
        }
        if (!ok && pool_elastic && !pp_on) {
            // If fine tail chunks were exhausted or free VRAM dropped mid-ensure, force-borrow remaining chunks or trim coarse tail.
            fb_rem = 0;
            if (pool_arena.can_take_chunk(scratch_end)) {
                ok = kv_arena.ensure_with(eff_tokens, take_from_pool);
            }
            if (!ok) {
                const size_t rem_need = kv_arena.bytes_needed(eff_tokens);
                shrink_hot_pool_for_kv(rem_need + (256ull << 20) + pool_arena.chunk_size());
                ok = kv_arena.ensure(eff_tokens);
            }
            if (!ok) {
                const size_t rem_need = kv_arena.bytes_needed(eff_tokens);
                shrink_hot_pool_for_kv(rem_need + (512ull << 20) + pool_arena.chunk_size());
                ok = kv_arena.ensure(eff_tokens);
            }
        }
        const size_t borrowed_now = kv_arena.borrowed_chunks() - before_borrowed;
        if (borrowed_now > 0 || tier.nhot_active != old_nhot) {
            vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
            if (d_tab_all) {
                for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
                    if (tab_dirty[sl]) tab_flush((int)sl);
                CK(cudaStreamSynchronize(st));
            }
            if (sm120_overlap_on) refresh_sm120_overlap_tables();
            if (borrowed_now > 0) {
                std::fprintf(stderr, "[kv] elastic pool borrow: %zu chunks (%.1f MiB), hot slots %d -> %d (zero driver churn)\n",
                             borrowed_now, (double)(borrowed_now * gran) / 1048576.0, old_nhot, tier.nhot_active);
            }
        }
        if (!ok) return false;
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

// sp-pp-pool + Milestone 1 + P07/P15: borrow the row scratch + layer-major super-batch buffers + static ExpDesc staging plan
// from the coldest hot expert slots. Returns the per-chunk size C (Tmax when borrow is not possible / not useful).
int Engine::pp_begin(int n_tokens, int tmax, bool allow_super) {
    if (pp_on) return pp_T;
    tmax = ncx::clamp_prefill_tmax(tmax, Tmax);
    if (kv_elastic && pos + n_tokens <= max_ctx) {
        if (!ensure_kv_for(pos + n_tokens)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + n_tokens); std::exit(5); }
    }
    if (std::getenv("NCX_PP_CHUNK") && pp_max <= 0) return tmax;
    const double eff_vram_gib = (vram_cap_gib > 0.0)
        ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
        : (double)arch.vram_bytes / 1073741824.0;
    if (!std::getenv("NCX_PP_CHUNK") && eff_vram_gib < 7.5) return tmax;
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
    if (n_tokens <= tmax && pp_max <= tmax) return tmax;
    if (n_tokens < 2048 && n_tokens <= tmax) return tmax;
    const bool small_vram = eff_vram_gib < 10.5;
    const bool mid_vram = !small_vram && eff_vram_gib < 17.0;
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
    // P07: only reserve/evict super_T buffers when allow_super is true (prefill_prompt / P15 serve super-batch).
    // P15: raise borrow share on 8 GB cards to 0.78 (MAX=32768) so S=7..8 unlocks +31..59% 64K prefill instead of regressing at 0.35 (S=1).
    const bool lm_env = !std::getenv("NCX_PP_LM") || std::atoi(std::getenv("NCX_PP_LM")) != 0;
    const size_t n_moe = pack.moe_ids.size();
    const int nscr_total = tier.nscratch + std::max(0, stage_n);
    const int pf_half_est = std::max(1, nscr_total / 2);
    const size_t max_stg_groups = n_moe * (size_t)((NEXP + pf_half_est - 1) / pf_half_est);
    const size_t tab_need = (n_moe + max_stg_groups) * (size_t)NEXP * sizeof(ncx::ExpDesc) + 4096;
    const size_t per_tok_lm = (size_t)R * H * 4 + (size_t)LAT * 2 + (size_t)LAT * 8 + (size_t)TOPK * 4 + (size_t)TOPK * 4;
    const size_t zacc_s1_need = (size_t)T * LAT * 8 + 256;

    // When --kv-resident streamed host KV is active and prefill exceeds res_cells, reserve a reusable 1-layer VRAM
    // mirror (K + V + idx_k, or idx_k alone if very tight) inside the prefill arena BEFORE sizing super_T so BOTH
    // super-batch prefill AND single-chunk HIP/CUDA serve prefill run DSA indexer + MQA 100% from VRAM!
    size_t kv_mir_need = 0;
    int kv_mir_plan_cells = 0;
    int kv_ik_plan_cells = 0;
    if (kv_stream_on) {
        const int target_cells = std::min(max_ctx, pos + n_tokens);
        if (target_cells > kv_resident_cells) {
            const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
            const size_t k_b = ((size_t)target_cells * kv_rb + 255u) & ~size_t{255};
            const size_t ik_b = ((size_t)target_cells * (size_t)IDX_HD * 2u + 255u) & ~size_t{255};
            const size_t full_1l = 2u * k_b + ik_b + 768u;
            const size_t min_base = row_need + extra + ((allow_super && lm_env) ? (tab_need + zacc_s1_need) : 0u);
            const size_t max_tot = (size_t)(frac * (double)hot_span);
            const size_t mir_cap = (size_t)(0.25 * (double)hot_span);
            if (full_1l <= mir_cap && min_base + full_1l <= max_tot) {
                kv_mir_need = full_1l;
                kv_mir_plan_cells = target_cells;
                kv_ik_plan_cells = target_cells;
            } else if (ik_b + 256u <= mir_cap && min_base + ik_b + 256u <= max_tot) {
                kv_mir_need = ik_b + 256u;
                kv_ik_plan_cells = target_cells;
            }
        }
    }

    int super_T = T;
    if (allow_super && lm_env && n_tokens > T) {
        const double hot_gib = (double)hot_span / 1073741824.0;
        int default_cap = (hot_gib >= 18.0) ? 65536 : 32768;
        if (const char* v = std::getenv("NCX_PP_LM_MAX")) default_cap = std::max(T, std::atoi(v));
        const double default_lm_frac = small_vram ? 0.78 : (mid_vram ? 0.55 : 0.35);
        const double lm_frac = std::getenv("NCX_PP_LM_FRAC") ? std::atof(std::getenv("NCX_PP_LM_FRAC")) : default_lm_frac;
        const size_t max_borrow = (size_t)(std::min(frac, lm_frac) * (double)hot_span);
        int cand = std::min(n_tokens, default_cap);
        while (cand > T) {
            const size_t lm_bytes = (size_t)cand * per_tok_lm + 4096;
            if (row_need + extra + tab_need + kv_mir_need + lm_bytes <= max_borrow) { super_T = cand; break; }
            cand = std::max(T, ((cand / T) - 1) * T);
        }
    }
    const bool use_multi = (super_T > T);
    const size_t lm_need = use_multi ? ((size_t)super_T * per_tok_lm + 4096) : (allow_super && lm_env ? zacc_s1_need : 0);
    const size_t need = row_need + extra + (allow_super && lm_env ? tab_need : 0) + lm_need + kv_mir_need;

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
    tier.nslots += std::max(0, stage_n);
    tier.nscratch += std::max(0, stage_n);
    pp_saved_split_slots_cap = split_slots_cap;
    d_arena = tier.d_pool + start + extra;
    arena_cap = hot_end - start - extra;
    arena_used = 0;
    dmode = 2;
    pp_aliasing = true;
    alloc_row_scratch((size_t)T);
    pp_aliasing = false;
    const int pf_half = std::max(1, tier.nscratch / 2);
    const int pf_sbase = tier.nslots - tier.nscratch;
    size_t n_stg = 0;
    pp_stg_groups.clear();
    pp_layer_g0.assign(n_moe, 0);
    pp_layer_gn.assign(n_moe, 0);
    d_pp_res_tab = nullptr;
    d_pp_stg_tabs = nullptr;
    d_pp_r4_stg = nullptr;
    d_pp_r4_tabs = nullptr;
    pp_r4_cap_slots = 0;
    d_pp_kv_k = nullptr;
    d_pp_kv_v = nullptr;
    d_pp_kv_ik = nullptr;
    pp_kv_mirror_cells = 0;
    pp_kv_ik_cells = 0;
    dsa_mir_kc = nullptr;
    dsa_mir_vc = nullptr;
    dsa_mir_ikc = nullptr;
    d_lm_streams = nullptr;
    d_lm_latent = nullptr;
    d_lm_zacc = nullptr;
    d_lm_ids = nullptr;
    d_lm_wts = nullptr;
    if (kv_mir_plan_cells > 0) {
        const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
        d_pp_kv_k = dalloc<uint8_t>((size_t)kv_mir_plan_cells * kv_rb);
        d_pp_kv_v = dalloc<uint8_t>((size_t)kv_mir_plan_cells * kv_rb);
        d_pp_kv_ik = dalloc<bf16>((size_t)kv_ik_plan_cells * IDX_HD);
        pp_kv_mirror_cells = kv_mir_plan_cells;
        pp_kv_ik_cells = kv_ik_plan_cells;
    } else if (kv_ik_plan_cells > 0) {
        d_pp_kv_ik = dalloc<bf16>((size_t)kv_ik_plan_cells * IDX_HD);
        pp_kv_ik_cells = kv_ik_plan_cells;
    }
    if (allow_super && lm_env) {
        // Allocate static ExpDesc tables + layer-major buffers inside the same borrowed arena
        d_pp_res_tab = dalloc<ncx::ExpDesc>(n_moe * NEXP);
        // Build static resident & off-card staging plan for ALL MoE layers ONCE (zero host sync during prefill!)
        std::vector<ncx::ExpDesc> h_res(n_moe * NEXP);
        for (size_t m = 0; m < n_moe; ++m) {
            std::vector<int> off_e;
            off_e.reserve(NEXP);
            for (int e = 0; e < NEXP; ++e) {
                const size_t g = m * NEXP + (size_t)e;
                ncx::ExpDesc d = h_tab_meta[g];
                const int r = tier.res[g];
                if (r >= 0 && r < tier.nhot_active) {
                    d.base = tier.d_pool + tier.slot_off[(size_t)r];
                } else {
                    d.base = nullptr;
                    off_e.push_back(e);
                }
                h_res[g] = d;
            }
            pp_layer_g0[m] = (int)pp_stg_groups.size();
            for (size_t idx = 0; idx < off_e.size(); idx += (size_t)pf_half) {
                const int gi = (int)pp_stg_groups.size();
                const int half = gi & 1;
                PPStgGroup grp;
                grp.moe_slot = (int)m;
                grp.half = half;
                const size_t cnt = std::min((size_t)pf_half, off_e.size() - idx);
                grp.gs.reserve(cnt);
                grp.slots.reserve(cnt);
                for (size_t j = 0; j < cnt; ++j) {
                    const int e = off_e[idx + j];
                    grp.gs.push_back((int)(m * NEXP) + e);
                    grp.slots.push_back(pf_sbase + half * pf_half + (int)j);
                }
                pp_stg_groups.push_back(std::move(grp));
            }
            pp_layer_gn[m] = (int)pp_stg_groups.size() - pp_layer_g0[m];
        }
        n_stg = pp_stg_groups.size();
        d_pp_stg_tabs = n_stg ? dalloc<ncx::ExpDesc>(n_stg * NEXP) : nullptr;
        if (use_multi) {
            d_lm_streams = dalloc<float>((size_t)super_T * R * H);
            d_lm_latent = dalloc<bf16>((size_t)super_T * LAT);
            d_lm_zacc = dalloc<double>((size_t)super_T * LAT);
            d_lm_ids = dalloc<int32_t>((size_t)super_T * TOPK);
            d_lm_wts = dalloc<float>((size_t)super_T * TOPK);
        } else {
            d_lm_streams = d_streams;
            d_lm_latent = d_latent;
            d_lm_zacc = dalloc<double>((size_t)T * LAT);
            d_lm_ids = d_topk_ids;
            d_lm_wts = d_topk_wts;
        }
        // Upload static resident + staging ExpDesc tables ONCE (sync memcpy from local stack vectors)
        CK(cudaMemcpy(d_pp_res_tab, h_res.data(), h_res.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        if (n_stg > 0) {
            std::vector<ncx::ExpDesc> h_stg(n_stg * NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
            for (size_t gi = 0; gi < n_stg; ++gi) {
                const PPStgGroup& grp = pp_stg_groups[gi];
                for (size_t j = 0; j < grp.gs.size(); ++j) {
                    const int g = grp.gs[j];
                    const int e = g % NEXP;
                    ncx::ExpDesc d = h_tab_meta[(size_t)g];
                    d.base = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
                    h_stg[gi * NEXP + (size_t)e] = d;
                }
            }
            CK(cudaMemcpy(d_pp_stg_tabs, h_stg.data(), h_stg.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
#if !defined(STRATA_USE_HIP)
            // P19: unpack each staged raw IQ expert ONCE to R4 per super-batch round when S >= 2 and spare arena slack fits!
            static const int r4_pp_env = std::getenv("NCX_PP_UNPACK_R4") ? std::atoi(std::getenv("NCX_PP_UNPACK_R4")) : 1;
            if (r4_pp_env != 0 && pack.is_gguf && use_multi && n_stg > 0) {
                constexpr size_t R4_MAT_B = (size_t)(IDIM * LAT / 256) * 144u;
                constexpr size_t R4_SLAB_B = 2u * R4_MAT_B;
                size_t max_grp = 0;
                bool any_raw_iq = false;
                for (const auto& grp : pp_stg_groups) {
                    if (grp.gs.size() > max_grp) max_grp = grp.gs.size();
                    if (!any_raw_iq) {
                        for (int g : grp.gs) {
                            const auto& dm = h_tab_meta[(size_t)g];
                            if (ncx::r4_code_for(dm.c1) || ncx::r4_code_for(dm.c2)) { any_raw_iq = true; break; }
                        }
                    }
                }
                const size_t r4_stg_bytes = max_grp * R4_SLAB_B;
                const size_t r4_tab_bytes = n_stg * NEXP * sizeof(ncx::ExpDesc);
                const size_t spare = (arena_cap > arena_used + 512u) ? (arena_cap - arena_used - 512u) : 0u;
                if (any_raw_iq && max_grp > 0 && r4_stg_bytes + r4_tab_bytes <= spare) {
                    d_pp_r4_stg = dalloc<uint8_t>(r4_stg_bytes);
                    d_pp_r4_tabs = dalloc<ncx::ExpDesc>(n_stg * NEXP);
                    pp_r4_cap_slots = max_grp;
                    std::vector<ncx::ExpDesc> h_r4(n_stg * NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
                    for (size_t gi = 0; gi < n_stg; ++gi) {
                        const PPStgGroup& grp = pp_stg_groups[gi];
                        for (size_t j = 0; j < grp.gs.size(); ++j) {
                            const int g = grp.gs[j];
                            const int e = g % NEXP;
                            ncx::ExpDesc d = h_tab_meta[(size_t)g];
                            const uint8_t rc1 = ncx::r4_code_for(d.c1);
                            const uint8_t rc2 = ncx::r4_code_for(d.c2);
                            if (rc1 || rc2) {
                                d.base = d_pp_r4_stg + j * R4_SLAB_B;
                                d.w2off = (uint32_t)R4_MAT_B;
                                if (rc1) d.c1 = rc1;
                                if (rc2) d.c2 = rc2;
                            } else {
                                d.base = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
                            }
                            h_r4[gi * NEXP + (size_t)e] = d;
                        }
                    }
                    CK(cudaMemcpy(d_pp_r4_tabs, h_r4.data(), h_r4.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                }
            }
#endif
        }
    }
    dmode = 0;
    pp_arena_lo = start + extra;
    pp_arena_hi = start + extra + arena_used;
    pp_arena_bytes = arena_used;
