// ncx: ncx_main_kv_pool.cuh - part 06 of the ncx_main split. shrink/restore hot pool for KV, ensure_kv_for, pp_begin
    const double keep_gib = std::getenv("NCX_RAM_KEEP_GIB") ? std::atof(std::getenv("NCX_RAM_KEEP_GIB")) : (vision_loaded_cpu ? 5.0 : 2.0);
    {
        if (ram_gib < 0) ncx_trim_working_set();
        const double avail_gib = ncx_host_avail_bytes() / 1073741824.0;
        const double total_phys_gib = ncx_host_total_phys_bytes() / 1073741824.0;
        const double kv_headroom_gib = kv_stream_on
            ? (8.0 * (double)max_ctx * (2.0 * (double)nc_kv_row_bytes(ATT_HD, kv_type) + 256.0) / 1073741824.0)
            : 0.0;
        double commit_avail_gib = -1.0, commit_total_gib = -1.0;
        const double commit_usable = ncx_host_commit_usable_gib(vision_loaded_cpu, &commit_avail_gib, &commit_total_gib);
        const double pre_commit_req = ram_gib;
        bool commit_clamped = false;
#if defined(_WIN32)
        constexpr bool kIsWin = true;
#else
        constexpr bool kIsWin = false;
#endif
#if defined(STRATA_USE_HIP)
        constexpr bool kIsHip = true;
#else
        constexpr bool kIsHip = false;
#endif
        const bool uma_ram_tier_env = std::getenv("NCX_UMA_RAM_TIER") != nullptr;
        double ram_budget_gib = ncx::compute_pinned_budget_gib(
            ram_gib, avail_gib, keep_gib, total_phys_gib, kv_headroom_gib,
            kIsWin, kIsHip, arch.integrated, uma_ram_tier_env, vision_loaded_cpu,
            commit_usable, &commit_clamped);
        if (commit_clamped) {
            std::fprintf(stderr, "[ncx] Windows commit headroom: capping pinned RAM %.2f -> %.2f GiB (avail commit %.2f / %.2f GiB)\n",
                         pre_commit_req > 0.0 ? pre_commit_req : std::max(0.0, avail_gib - keep_gib),
                         ram_budget_gib, commit_avail_gib, commit_total_gib);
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
                    uint8_t* dptr = nullptr;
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
                        uint8_t* dp = nullptr;
                        cudaError_t rc = cudaHostAlloc((void**)&p, (size_t)chunks[ci].bytes, cudaHostAllocMapped);
                        if (rc == cudaSuccess && p != nullptr) {
                            void* dtmp = nullptr;
                            if (cudaHostGetDevicePointer(&dtmp, p, 0) == cudaSuccess && dtmp != nullptr) {
                                dp = reinterpret_cast<uint8_t*>(dtmp);
                            } else {
                                (void)cudaGetLastError();
                            }
                        } else {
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
                            chunks[ci].dptr = dp;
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
                tier.pin_ptr.assign(total_experts, nullptr);
                tier.pin_dev.assign(total_experts, nullptr);
                tier.pin_slices.reserve(nch);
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
                    tier.pin_slices.push_back(Tier::PinSlice{ch.ptr, ch.dptr, ch.bytes});
                    for (size_t j = 0; j < ch.ids.size(); ++j) {
                        const int g = ch.ids[j];
                        tier.pin_ptr[(size_t)g] = ch.ptr + ch.offs[j];
                        tier.pin_dev[(size_t)g] = ch.dptr ? (ch.dptr + ch.offs[j]) : nullptr;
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
                const double t_done = now_s();
                std::fprintf(stderr, "[ncx] pinned RAM tier: %.2f GiB pipelined (%zu x %d MiB arenas) in %.1fs (%.2f GB/s)%s\n",
                             total_ok_bytes / 1073741824.0, tier.pin_slices.size(), pin_chunk_mb, t_done - t0,
                             (t_done > t0) ? (double)total_ok_bytes / ((t_done - t0) * 1e9) : 0.0,
                             all_read_ok ? "" : " [partial]");
            } else
#endif
            {
            // Sliced pinned allocation (#12078): pack experts into slices (default 512 MiB, NCX_PIN_SLICE_MIB) so Windows WDDM's
            // single-allocation cudaHostAlloc ceiling doesn't cap the pinned tier when ample host RAM is available.
            uint64_t slice_bytes = 512ull << 20;
            if (const char* sv = std::getenv("NCX_PIN_SLICE_MIB")) {
                const int mib = std::atoi(sv);
                if (mib > 0) slice_bytes = (uint64_t)mib << 20;
            }
            struct PinJob {
                int g = -1;
                uint8_t* h = nullptr;
                uint8_t* d = nullptr;
            };
            auto try_alloc_slice = [](uint64_t bytes, uint8_t*& out_h, uint8_t*& out_d, cudaError_t& out_rc) -> bool {
                out_h = nullptr;
                out_d = nullptr;
                out_rc = cudaHostAlloc((void**)&out_h, (size_t)bytes, cudaHostAllocMapped);
                if (out_rc == cudaSuccess && out_h != nullptr) {
                    void* dptr = nullptr;
                    if (cudaHostGetDevicePointer(&dptr, out_h, 0) == cudaSuccess && dptr != nullptr) {
                        out_d = reinterpret_cast<uint8_t*>(dptr);
                    } else {
                        (void)cudaGetLastError();
                    }
                    return true;
                }
                (void)cudaGetLastError();
                out_h = nullptr;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
                // #12479: on Windows CUDA 13.3+ WDDM, retrying cudaMallocHost after an OOM/208 failure on cudaHostAlloc
                // poisons the CUDA context with CUDA_ERROR_ALREADY_MAPPED (208). Stop immediately and keep prior slices.
                if (ncx::is_wddm_pin_stop_error((int)out_rc)) return false;
#endif
                out_rc = cudaMallocHost(&out_h, (size_t)bytes);
                if (out_rc == cudaSuccess && out_h != nullptr) return true;
                if (out_h) { (void)cudaFreeHost(out_h); out_h = nullptr; }
                (void)cudaGetLastError();
                return false;
            };

            std::vector<Tier::PinSlice> slices;
            std::vector<PinJob> jobs;
            uint64_t total_pinned = 0;
            size_t mapped_slices = 0;
            size_t ri = 0;
            while (ri < ram_order.size() && total_pinned < budget) {
                while (ri < ram_order.size() && pack.experts[(size_t)ram_order[ri]].bytes == 0) ++ri;
                if (ri >= ram_order.size()) break;
                const uint64_t first_eb_al = ((uint64_t)pack.experts[(size_t)ram_order[ri]].bytes + 15ull) & ~15ull;
                if (total_pinned + first_eb_al > budget) break;

                uint64_t sbytes = 0;
                std::vector<std::pair<int, uint64_t>> batch;
                const uint64_t max_slice = std::min<uint64_t>(std::max<uint64_t>(slice_bytes, first_eb_al), budget - total_pinned);
                while (ri < ram_order.size()) {
                    const int g = ram_order[ri];
                    const uint64_t eb = pack.experts[(size_t)g].bytes;
                    if (eb == 0) { ++ri; continue; }
                    const uint64_t eb_al = (eb + 15ull) & ~15ull;
                    if (total_pinned + sbytes + eb_al > budget) break;
                    if (!batch.empty() && sbytes + eb_al > max_slice) break;
                    batch.emplace_back(g, sbytes);
                    sbytes += eb_al;
                    ++ri;
                }
                if (batch.empty() || sbytes == 0) break;

                uint8_t* sh = nullptr;
                uint8_t* sd = nullptr;
                cudaError_t alloc_rc = cudaSuccess;
                bool ok = try_alloc_slice(sbytes, sh, sd, alloc_rc);
                bool hit_ceiling = false;
                if (!ok) {
                    std::fprintf(stderr, "[ncx] pinned RAM tier: slice %zu (%.0f MiB) failed after %.2f GiB (%s)\n",
                                 slices.size(), sbytes / 1048576.0, total_pinned / 1073741824.0, cudaGetErrorString(alloc_rc));
                    bool try_half = true;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
                    // #12479: do not retry a half-slice after WDDM OOM/ALREADY_MAPPED (208); keep prior slices intact.
                    if (ncx::is_wddm_pin_stop_error((int)alloc_rc)) {
                        std::fprintf(stderr, "[ncx] pinned RAM tier: WDDM pin ceiling reached at %.2f GiB (%zu slices kept); remaining experts -> pageable/PACK\n",
                                     total_pinned / 1073741824.0, slices.size());
                        try_half = false;
                    }
#endif
                    // Try one half-size slice to reclaim partial headroom below the OS ceiling, then stop cleanly.
                    if (try_half) {
                    const uint64_t half_cap = sbytes / 2;
                    std::vector<std::pair<int, uint64_t>> half_batch;
                    uint64_t half_bytes = 0;
                    for (const auto& entry : batch) {
                        const uint64_t eb_al = ((uint64_t)pack.experts[(size_t)entry.first].bytes + 15ull) & ~15ull;
                        if (half_bytes + eb_al > half_cap) break;
                        half_batch.emplace_back(entry.first, half_bytes);
                        half_bytes += eb_al;
                    }
                    if (!half_batch.empty() && half_bytes > 0 && half_bytes < sbytes) {
                        ok = try_alloc_slice(half_bytes, sh, sd, alloc_rc);
                        if (ok) {
                            batch.swap(half_batch);
                            sbytes = half_bytes;
                        } else {
                            std::fprintf(stderr, "[ncx] pinned RAM tier: half-size slice (%.0f MiB) also failed (%s); stopping cleanly\n",
                                         half_bytes / 1048576.0, cudaGetErrorString(alloc_rc));
                        }
                    }
                    }
                    hit_ceiling = true;
                }
                if (!ok) break;

                slices.push_back(Tier::PinSlice{sh, sd, sbytes});
                if (sd != nullptr) ++mapped_slices;
                for (const auto& entry : batch) {
                    jobs.push_back(PinJob{entry.first, sh + entry.second, sd ? (sd + entry.second) : nullptr});
                }
                total_pinned += sbytes;
                if (hit_ceiling) break;
            }

            if (slices.empty()) {
                std::fprintf(stderr, "[ncx] pinned RAM tier: unavailable; experts remain on pageable/PACK\n");
            } else {
                // P27: sort disk reads by ascending file offset so NVMe/SSD read-ahead streams sequentially
                std::sort(jobs.begin(), jobs.end(), [&](const PinJob& a, const PinJob& b) {
                    return pack.experts[(size_t)a.g].off < pack.experts[(size_t)b.g].off;
                });
                std::atomic<bool> read_ok{true};
                std::atomic<size_t> next_idx{0};
                const int nth = (int)std::min<size_t>(16, jobs.size());
                std::vector<std::thread> th;
                th.reserve((size_t)nth);
                for (int t = 0; t < nth; ++t)
                    th.emplace_back([&]() {
                        while (read_ok.load(std::memory_order_relaxed)) {
                            const size_t i0 = next_idx.fetch_add(8, std::memory_order_relaxed);
                            if (i0 >= jobs.size()) break;
                            const size_t i1 = std::min(i0 + 8, jobs.size());
                            for (size_t i = i0; i < i1; ++i) {
                                const PinJob& j = jobs[i];
                                const ncx::Expert& x = pack.experts[(size_t)j.g];
                                if (!pack.pread_expert(x, j.h)) {
                                    read_ok.store(false, std::memory_order_relaxed);
                                    return;
                                }
                            }
                        }
                    });
                for (auto& x : th) x.join();
                if (!read_ok.load()) {
                    for (auto& s : slices) {
                        if (s.h) (void)cudaFreeHost(s.h);
                    }
                    std::fprintf(stderr, "[ncx] pinned RAM tier: pack read failed; its experts remain on PACK/pageable\n");
                } else {
                    tier.pin_slices.swap(slices);
                    tier.pin_ptr.assign(total_experts, nullptr);
                    tier.pin_dev.assign(total_experts, nullptr);
                    for (const PinJob& j : jobs) {
                        tier.pin_ptr[(size_t)j.g] = j.h;
                        tier.pin_dev[(size_t)j.g] = j.d;
                    }
                    tier.pin_bytes = total_pinned;
                    std::fprintf(stderr, "[ncx] pinned RAM tier: %.2f GiB in %zu slice(s) (%.0f MiB target, %zu mapped)\n",
                                 tier.pin_bytes / 1073741824.0, tier.pin_slices.size(),
                                 slice_bytes / 1048576.0, mapped_slices);
                }
            }
            }
        }
    }
    // Auto-sized ordinary-pageable overflow tier: fills remaining free host RAM whenever pinned RAM stops short of local experts,
    // eliminating Windows ~15 GiB pin ceilings and 32 GB RAM SSD cliffs. NCX_PAGEABLE_RAM_GIB=0 disables; explicit value overrides.
#include "ncx_main_kv_pool_n4_local.cuh"
#include "ncx_main_kv_pool_kv_ensure.cuh"
#include "ncx_main_kv_pool_encode_image_elastic.cuh"
#include "ncx_main_kv_pool_pp_begin.cuh"
