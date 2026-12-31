// ncsy: ncsy_engine_state.cuh - part 02 of the ncsy_engine split. alloc_state, reset, pp arena/borrow, layer coeff helpers
            if (!dst) continue;
            exp_dev[i] = dst;
            pool_bytes += abb;
            const uint32_t ck = slab_class(i);
            auto& vec = vram_classes[ck];
            exp_slot_idx[i] = static_cast<int>(vec.size());
            vec.push_back(VramSlot{exp_dev[i], i, 0, 0});
            if (!is_gguf) {
                q.memcpy(exp_dev[i], sec4 + ents[i].body_off, bb);
                ++n_resident;
                if ((n_resident & 255) == 0) q.wait();
            } else {
                vram_list.push_back(i);
                ++n_resident;
            }
        }
        if (is_gguf && !vram_list.empty()) {
            // Parallel 2-bank host transpose into pin[0..63] + overlapped DMA into VRAM!
            const int kHalf = kScratch / 2;
            sycl::event bev[2];
            bool bused[2] = {false, false};
            int b = 0;
            for (size_t i0 = 0; i0 < vram_list.size(); i0 += static_cast<size_t>(kHalf)) {
                const size_t cnt = std::min<size_t>(static_cast<size_t>(kHalf), vram_list.size() - i0);
                if (bused[b]) bev[b].wait();
                pool->run(static_cast<int>(cnt), [&](int k) {
                    const int ei = vram_list[i0 + static_cast<size_t>(k)];
                    const uint8_t *w1 = nullptr, *w2 = nullptr;
                    gguf_split_ptrs(ei, w1, w2);
                    gguf_transpose_expert(ei, w1, w2, pin[b * kHalf + k]);
                });
                for (size_t k = 0; k < cnt; ++k) {
                    const int ei = vram_list[i0 + k];
                    bev[b] = q.memcpy(exp_dev[ei], pin[b * kHalf + static_cast<int>(k)], gpu_slab_bytes(ei));
                }
                bused[b] = true;
                b ^= 1;
            }
        }
        q.wait();
    }
    std::fprintf(stderr, "[ncsy] experts resident %d / %zu (%.2f GiB, %zu size classes, density-seeded), load done %.1fs\n",
                 n_resident, ents.size(), pool_bytes / 1073741824.0, vram_classes.size(), now_s() - t0);

    exp_host.assign(ents.size(), nullptr);
    exp_page.assign(ents.size(), nullptr);
    if (!ents.empty()) {
        double avail_gib = 8.0, total_ram_gib = 16.0;
#ifdef _WIN32
        K32EmptyWorkingSet(GetCurrentProcess());
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        avail_gib = static_cast<double>(ms.ullAvailPhys) / 1073741824.0;
        total_ram_gib = static_cast<double>(ms.ullTotalPhys) / 1073741824.0;
#else
        {
            std::ifstream mi("/proc/meminfo");
            std::string line;
            while (std::getline(mi, line)) {
                std::istringstream iss(line);
                std::string key;
                uint64_t val = 0;
                if (!(iss >> key >> val)) continue;
                if (key == "MemAvailable:") avail_gib = static_cast<double>(val) / (1024.0 * 1024.0);
                else if (key == "MemTotal:") total_ram_gib = static_cast<double>(val) / (1024.0 * 1024.0);
            }
            // Issue #12329: respect Linux cgroup v1/v2 container memory limits (LXC/Docker) in expert host RAM budgeting.
            auto read_u64 = [](const char* path, uint64_t& out) -> bool {
                std::ifstream f(path);
                std::string s;
                if (!(f >> s) || s == "max") return false;
                char* end = nullptr;
                unsigned long long v = std::strtoull(s.c_str(), &end, 10);
                if (!end || *end != '\0') return false;
                out = static_cast<uint64_t>(v);
                return true;
            };
            uint64_t lim = 0, cur = 0;
            const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) && read_u64("/sys/fs/cgroup/memory.current", cur);
            const bool cg_v1 = !cg_v2 && read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) &&
                               read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur);
            if ((cg_v2 || cg_v1) && lim > 0 && lim < (1ull << 60)) {
                uint64_t reclaimable = 0;
                std::ifstream st(cg_v2 ? "/sys/fs/cgroup/memory.stat" : "/sys/fs/cgroup/memory/memory.stat");
                std::string k;
                uint64_t v = 0;
                while (st >> k >> v) {
                    if (cg_v2) {
                        if (k == "inactive_file" || k == "file") reclaimable = std::max(reclaimable, v);
                    } else {
                        if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file") {
                            reclaimable = std::max(reclaimable, v);
                        }
                    }
                }
                const uint64_t eff_used = cur > reclaimable ? (cur - reclaimable) : 0;
                const double cg_avail_gib = static_cast<double>(lim > eff_used ? (lim - eff_used) : 0) / 1073741824.0;
                const double cg_tot_gib = static_cast<double>(lim) / 1073741824.0;
                if (cg_avail_gib < avail_gib) avail_gib = cg_avail_gib;
                if (cg_tot_gib < total_ram_gib) total_ram_gib = cg_tot_gib;
            }
        }
#endif
        std::fprintf(stderr, "[ncsy] host RAM available %.2f GiB of %.2f GiB\n", avail_gib, total_ram_gib);
        // Reserve headroom for lazy host-pinned DSA KV (--kv-resident) so expert pinning never starves long-ctx KV growth
        const double lazy_kv_reserve_gib = (kv_stream_on && kv_host_lazy)
            ? std::min(static_cast<double>(kv_stream.size()) * static_cast<double>(o.max_ctx) * static_cast<double>(kKvLayerRowBytes) / 1073741824.0,
                       static_cast<double>(kv_host_pin_cap) / 1073741824.0 * 0.5)
            : 0.0;
        const double eff_avail_gib = std::max(0.0, avail_gib - lazy_kv_reserve_gib);
        const double os_headroom = (total_ram_gib <= 36.0) ? 4.2 : 6.0;
        double pinned_budget = o.ram_gib;
        double page_budget = 0.0;
        if (pinned_budget < 0) {
            const double total_host_budget = std::max(0.0, eff_avail_gib - os_headroom);
            pinned_budget = std::max(0.0, std::min(total_host_budget, eff_avail_gib - 5.5));
            page_budget = std::max(0.0, total_host_budget - pinned_budget);
        } else {
            const double total_host_budget = std::max(0.0, eff_avail_gib - os_headroom);
            page_budget = std::max(0.0, total_host_budget - pinned_budget);
        }
        if (std::getenv("NCSY_NO_PAGEABLE")) page_budget = 0.0;
        std::fprintf(stderr, "[ncsy] host expert tier budgets: pinned %.2f GiB, pageable %.2f GiB (OS headroom %.1f GiB)\n",
                     pinned_budget, page_budget, os_headroom);

        std::vector<int> order;
        for (size_t i = 0; i < ents.size(); ++i) if (!exp_dev[i]) order.push_back(static_cast<int>(i));
        std::stable_sort(order.begin(), order.end(), density_cmp);

        std::atomic<int> read_fail{-1};
        auto fill_host_slab = [&](uint8_t* dst, int ei) {
            if (is_gguf) {
                if (!gpack->pread_expert(gpack->experts[static_cast<size_t>(ei)], dst)) {
                    int expected = -1;
                    read_fail.compare_exchange_strong(expected, ei);
                }
            } else {
                std::memcpy(dst, sec4 + ents[static_cast<size_t>(ei)].body_off, ents[static_cast<size_t>(ei)].body_bytes);
            }
        };
        auto check_read_fail = [&](const char* tier_name) {
            const int failed_ei = read_fail.load();
            if (failed_ei >= 0) {
                throw std::runtime_error(std::string("failed to read expert ") + std::to_string(failed_ei) +
                                         " into " + tier_name + " RAM from model file");
            }
        };

        size_t ord_pos = 0;
        if (pinned_budget > 0.1) {
            const size_t bud = static_cast<size_t>(pinned_budget * 1073741824.0);
            const size_t chunk_sz = 64u << 20;
            uint8_t* cur = nullptr;
            size_t used = 0, cap = 0;
            std::vector<std::pair<uint8_t*, int>> todo;
            for (; ord_pos < order.size(); ++ord_pos) {
                const int i = order[ord_pos];
                if (layer_end >= 0) {
                    const int slot = i / 512;
                    bool owned = true;
                    if (slot >= 0 && slot < static_cast<int>(moe_lids.size())) {
                        const int mlid = moe_lids[slot];
                        owned = false;
                        for (size_t bi = 0; bi < lids.size(); ++bi) {
                            if (lids[bi] == mlid) { owned = owns_layer_idx(static_cast<int>(bi)); break; }
                        }
                    }
                    if (!owned) continue;
                }
                const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                if (ram_bytes + abb > bud) break;
                if (!cur || used + abb > cap) {
                    const size_t rem_bud = (bud > ram_bytes) ? (bud - ram_bytes) : 0;
                    cap = std::max(abb, std::min(chunk_sz, rem_bud));
                    cur = static_cast<uint8_t*>(sycl::malloc_host(cap, q));
                    if (!cur) break;
                    used = 0;
                }
                exp_host[i] = cur + used;
                used += abb;
                ram_bytes += abb;
                todo.push_back({exp_host[i], i});
            }
            pool->run(static_cast<int>(todo.size()), [&](int k) {
                fill_host_slab(todo[k].first, todo[k].second);
            });
            check_read_fail("pinned");
            n_ram = static_cast<int>(todo.size());
        }
        if (page_budget > 0.1 && ord_pos < order.size()) {
            const size_t bud = static_cast<size_t>(page_budget * 1073741824.0);
            const size_t chunk_sz = 64u << 20;
            uint8_t* cur = nullptr;
            size_t used = 0, cap = 0;
            std::vector<std::pair<uint8_t*, int>> todo;
            for (; ord_pos < order.size(); ++ord_pos) {
                const int i = order[ord_pos];
                const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                if (page_bytes + abb > bud) continue;
                if (!cur || used + abb > cap) {
                    const size_t rem_bud = (bud > page_bytes) ? (bud - page_bytes) : 0;
                    cap = std::max(abb, std::min(chunk_sz, rem_bud));
                    cur = static_cast<uint8_t*>(std::malloc(cap + 64));
                    if (!cur) break;
                    page_chunks.push_back(cur);
                    const uintptr_t al = (reinterpret_cast<uintptr_t>(cur) + 63u) & ~uintptr_t(63u);
                    cur = reinterpret_cast<uint8_t*>(al);
                    used = 0;
                }
                exp_page[i] = cur + used;
                used += abb;
                page_bytes += abb;
                todo.push_back({exp_page[i], i});
            }
            pool->run(static_cast<int>(todo.size()), [&](int k) {
                fill_host_slab(todo[k].first, todo[k].second);
            });
            check_read_fail("pageable");
            n_page = static_cast<int>(todo.size());
        }
        const bool shadow_all = is_gguf && adaptive_cache && dyn_cache && n_resident < static_cast<int>(ents.size());
        if ((pp_arena && pp_arena_bytes > 0) || shadow_all) {
            const uint8_t* lo = pp_arena;
            const uint8_t* hi = pp_arena + pp_arena_bytes;
            std::vector<int> tail_exps;
            for (size_t i = 0; i < ents.size(); ++i) {
                if (exp_dev[i] >= lo && exp_dev[i] < hi && !exp_host[i] && !exp_page[i]) tail_exps.push_back(static_cast<int>(i));
            }
            const size_t n_tail = tail_exps.size();
            if (shadow_all) {
                // GGUF: the adaptive cache may only evict experts that keep a RAM copy, so back the rest of VRAM too, coldest
                // first, as far as the pinned budget goes.
                std::vector<int> rest;
                for (size_t i = 0; i < ents.size(); ++i)
                    if (exp_dev[i] && !(exp_dev[i] >= lo && exp_dev[i] < hi) && !exp_host[i] && !exp_page[i]) rest.push_back(static_cast<int>(i));
                std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return density_cmp(b, a); });
                tail_exps.insert(tail_exps.end(), rest.begin(), rest.end());
            }
            const size_t pin_bud = (pinned_budget > 0.1) ? static_cast<size_t>(pinned_budget * 1073741824.0) : 0;
            const size_t pg_bud = (page_budget > 0.1) ? static_cast<size_t>(page_budget * 1073741824.0) : 0;
            size_t tpos = 0, sh_pin_bytes = 0, sh_pg_bytes = 0;
            int sh_pin = 0, sh_pg = 0;
            if (pin_bud > ram_bytes && !tail_exps.empty()) {
                const size_t chunk_sz = 64u << 20;
                uint8_t* cur = nullptr;
                size_t used = 0, cap = 0;
                std::vector<std::pair<uint8_t*, int>> todo;
                for (; tpos < tail_exps.size(); ++tpos) {
                    const int i = tail_exps[tpos];
                    const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                    const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                    if (ram_bytes + abb > pin_bud) break;
                    if (!cur || used + abb > cap) {
                        const size_t rem_bud = (pin_bud > ram_bytes) ? (pin_bud - ram_bytes) : 0;
                        cap = std::max(abb, std::min(chunk_sz, rem_bud));
                        cur = static_cast<uint8_t*>(sycl::malloc_host(cap, q));
                        if (!cur) break;
                        used = 0;
                    }
                    exp_host[i] = cur + used;
                    used += abb;
                    ram_bytes += abb;
                    sh_pin_bytes += abb;
                    todo.push_back({exp_host[i], i});
                }
                pool->run(static_cast<int>(todo.size()), [&](int k) {
                    fill_host_slab(todo[k].first, todo[k].second);
                });
                check_read_fail("pinned shadow");
                sh_pin = static_cast<int>(todo.size());
            }
            if (pg_bud > page_bytes && tpos < n_tail) {
                const size_t chunk_sz = 64u << 20;
                uint8_t* cur = nullptr;
                size_t used = 0, cap = 0;
                std::vector<std::pair<uint8_t*, int>> todo;
                for (; tpos < n_tail; ++tpos) {
                    const int i = tail_exps[tpos];
                    const size_t bb = std::max<size_t>(ents[i].body_bytes, gpu_slab_bytes(i));
                    const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
                    if (page_bytes + abb > pg_bud) break;
                    if (!cur || used + abb > cap) {
                        const size_t rem_bud = (pg_bud > page_bytes) ? (pg_bud - page_bytes) : 0;
                        cap = std::max(abb, std::min(chunk_sz, rem_bud));
                        cur = static_cast<uint8_t*>(std::malloc(cap + 64));
                        if (!cur) break;
                        page_chunks.push_back(cur);
                        const uintptr_t al = (reinterpret_cast<uintptr_t>(cur) + 63u) & ~uintptr_t(63u);
                        cur = reinterpret_cast<uint8_t*>(al);
                        used = 0;
                    }
                    exp_page[i] = cur + used;
                    used += abb;
                    page_bytes += abb;
                    sh_pg_bytes += abb;
                    todo.push_back({exp_page[i], i});
                }
                pool->run(static_cast<int>(todo.size()), [&](int k) {
                    fill_host_slab(todo[k].first, todo[k].second);
                });
                check_read_fail("pageable shadow");
                sh_pg = static_cast<int>(todo.size());
            }
            if (!tail_exps.empty()) {
                std::fprintf(stderr, "[ncsy] [pp-pool] shadow-backed %d/%zu resident experts (%.2f GiB pinned, %.2f GiB pageable)\n",
                             sh_pin + sh_pg, tail_exps.size(), sh_pin_bytes / 1073741824.0, sh_pg_bytes / 1073741824.0);
            }
        }
    }
    heat_init();
    const int n_file = static_cast<int>(ents.size()) - n_resident - n_ram - n_page;
#if !defined(_WIN32)
    // Issue #12329: drop clean mmap page cache after VRAM + RAM expert tiers are populated so containers do not OOM.
    if (mf.p && mf.size > 0 && n_file == 0) {
        (void)madvise(const_cast<uint8_t*>(mf.p), static_cast<size_t>(mf.size), MADV_DONTNEED);
    }
#endif
    std::fprintf(stderr, "[ncsy] 4-tier experts: VRAM %d (%.2f GiB) | pinned RAM %d (%.2f GiB) | pageable RAM %d (%.2f GiB) | file %d | total load %.1fs\n",
                 n_resident, pool_bytes / 1073741824.0, n_ram, ram_bytes / 1073741824.0, n_page, page_bytes / 1073741824.0, n_file, now_s() - t0);
    if (is_gguf) {
        int vc[16] = {}, hc[16] = {};
        for (size_t i = 0; i < ents.size(); ++i) {
            const int c = ents[i].w1_code - C_IQ1_S;
            if (c >= 0 && c < 16) { if (exp_dev[i]) ++vc[c]; else ++hc[c]; }
        }
        std::fprintf(stderr, "[ncsy] GGUF expert w1 VRAM{iq1s=%d iq1m=%d iq2xxs=%d iq2xs=%d iq2s=%d iq3xxs=%d iq3s=%d iq4xs=%d q4k=%d q8=%d} host{iq1s=%d iq1m=%d iq2xxs=%d iq2xs=%d iq2s=%d iq3xxs=%d iq3s=%d iq4xs=%d q4k=%d q8=%d}\n",
                     vc[0], vc[1], vc[2], vc[3], vc[4], vc[5], vc[6], vc[7], vc[8], vc[9],
                     hc[0], hc[1], hc[2], hc[3], hc[4], hc[5], hc[6], hc[7], hc[8], hc[9]);
    } else {
        int vc[16] = {}, hc[16] = {};
        for (size_t i = 0; i < ents.size(); ++i) {
            const int c = ents[i].w1_code;
            if (c >= 0 && c < 16) {
                if (exp_dev[i]) ++vc[c];
                else ++hc[c];
            }
        }
        std::fprintf(stderr, "[ncsy] expert w1 codecs VRAM{s2=%d s3=%d s4=%d s5=%d s6=%d e8p=%d mx4=%d} host{s2=%d s3=%d s4=%d s5=%d s6=%d e8p=%d mx4=%d}\n",
                     vc[C_S2K], vc[C_S3K], vc[C_S4K], vc[C_S5K], vc[C_S6K], vc[C_E8P], vc[C_MXFP4],
                     hc[C_S2K], hc[C_S3K], hc[C_S4K], hc[C_S5K], hc[C_S6K], hc[C_E8P], hc[C_MXFP4]);
    }

#ifdef _WIN32
    const int default_stage_pinned = 0;
#else
    const int default_stage_pinned = 1;
#endif
    const char* env_stage_pinned = std::getenv("NCSY_STAGE_PINNED");
    const char* env_cpu_moe = std::getenv("NCSY_CPU_MOE");
    const bool all_in_vram = !ents.empty() && (n_resident == static_cast<int>(ents.size()));
    // Issue #11668: on tight-VRAM Intel Arc cards (e.g., 12 GB Arc B580 where <45% of experts fit in VRAM and the rest
    // sit in pinned host RAM), streaming misses directly over PCIe in no-sync GPU mode stalls decode (~7 tok/s);
    // auto-enabling CPU MoE + pinned staging lifts B580 3x (~21 tok/s) while keeping 32 GB Arc Pro B70 untouched.
    const bool low_vram_host_spill = !ents.empty() && !all_in_vram &&
                                     (static_cast<size_t>(n_resident) * 100u < ents.size() * 45u) &&
                                     !std::getenv("NCSY_FORCE_ASYNC");
    const int stage_pinned = env_stage_pinned ? std::atoi(env_stage_pinned)
                                              : (low_vram_host_spill && (!env_cpu_moe || std::atoi(env_cpu_moe) != 0) ? 1 : default_stage_pinned);
    // On Linux, safely enable async_ok + graph replay when 100% of experts fit in VRAM (zero pinned-host PCIe reads);
    // keep safe stage_pinned=1 default for mixed VRAM+pinned on Linux unless NCSY_FORCE_ASYNC is explicitly set.
    async_ok = uniform_flags && !ents.empty() && !std::getenv("NCSY_NO_ASYNC") &&
               (!stage_pinned || (all_in_vram && !env_stage_pinned) || std::getenv("NCSY_FORCE_ASYNC") != nullptr);
    for (size_t i = 0; async_ok && i < ents.size(); ++i) if (!exp_dev[i] && !exp_host[i]) async_ok = false;
    if (env_cpu_moe) {
        cpu_moe_on = std::atoi(env_cpu_moe) != 0;
        if (cpu_moe_on) async_ok = false;
    } else {
        cpu_moe_on = !async_ok || low_vram_host_spill;
        if (cpu_moe_on) async_ok = false;
    }
    if (is_gguf && async_ok) {
        // Pre-transpose Tier-1 pinned slabs to their active GPU layout (SOA-16 or R4_SOA16) in-place!
        std::vector<int> pin_ids;
        for (size_t i = 0; i < ents.size(); ++i) if (exp_host[i]) pin_ids.push_back(static_cast<int>(i));
        if (!pin_ids.empty()) {
            pool->run(static_cast<int>(pin_ids.size()), [&](int k) {
                const int ei = pin_ids[static_cast<size_t>(k)];
                const ExpertEntry& e = ents[static_cast<size_t>(ei)];
                const size_t gbb = gpu_slab_bytes(ei);
                std::vector<uint8_t> tmp(gbb);
                gguf_transpose_expert(ei, exp_host[static_cast<size_t>(ei)], exp_host[static_cast<size_t>(ei)] + e.w2_off, tmp.data());
                std::memcpy(exp_host[static_cast<size_t>(ei)], tmp.data(), gbb);
            });
        }
        exp_host_soa = true;
    }
    // Only immutable device slots can change layout. In particular,
    // CPU workers, the promotion clock and the borrowed arena all read
    // the ordinary pack layout. Do not change any of their inputs.
    bool bmg = false;
    try {
        const auto arch = q.get_device().get_info<sycl::ext::oneapi::experimental::info::device::architecture>();
        bmg = arch == sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g21 ||
              arch == sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g31;
    } catch (...) {
        const std::string dn = q.get_device().get_info<sycl::info::device::name>();
        bmg = dn.find("B70") != std::string::npos || dn.find("B60") != std::string::npos ||
              dn.find("B580") != std::string::npos || dn.find("B570") != std::string::npos ||
              dn.find("Battlemage") != std::string::npos;
    }
    pinned_grid = bmg && i8pf && !no_xmx && uniform_flags && g_multi_lc && !ents.empty() &&
                  !std::getenv("NCSY_SIMPLE_MOE") && !std::getenv("NCSY_LCR1") && !std::getenv("NCSY_LCR2") &&
                  !std::getenv("NCSY_FAKE_STAGE") && !std::getenv("NCSY_ABL") && !n_file && !n_page;
    if (pinned_grid) {
        auto supported = [](int code) { return code == C_E8P || code == C_S3K || code == C_MXFP4; };
        for (size_t i = 0; i < ents.size(); ++i) {
            const auto& e = ents[i];
            if (!supported(e.w1_code) || !supported(e.w2_code) ||
                (!exp_dev[i] && !exp_host[i]) || ((e.w2_off | e.body_bytes) & 15u) ||
                e.w2_off < mat_bytes(e.w1_code, 4096, 768) || e.w2_off > e.body_bytes ||
                e.body_bytes - e.w2_off < mat_bytes(e.w2_code, 768, 4096)) {
                pinned_grid = false;
                break;
            }
        }
    }
    if (pinned_grid) {
        unsigned count = 0;
        auto pack = [&](uint8_t* weight, uint8_t& tag, int k) {
            if (tag == C_MXFP4) return;
            const int code = tag;
            auto* from = scratch[0];
            q.memcpy(from, weight, ExpertRows4::blocks * sb_bytes(code));
            q.parallel_for(sycl::range<1>(ExpertRows4::groups * 16), [=](sycl::id<1> i) {
                ExpertRows4::pack(from, weight, k, code, i[0] / 16, i[0] % 16);
            });
            tag = code == C_E8P ? C_E8P4 : C_S3K4;
            ++count;
        };
        for (const auto& cls : vram_classes) {
            const auto& slots = cls.second;
            for (size_t j = 0; j < fixed_slots(slots.size()); ++j) {
                const auto& slot = slots[j];
                if (pp_arena && slot.ptr >= pp_arena && slot.ptr < pp_arena + pp_arena_bytes) continue;
                auto& e = ents[slot.owner];
                pack(slot.ptr, e.w1_code, 768);
                pack(slot.ptr + e.w2_off, e.w2_code, 4096);
            }
        }
        q.wait_and_throw();
        stage_list = dalloc<StageCopy>(kScratch);
        stage_host = sycl::malloc_host<StageCopy>(kScratch, q);
        std::fprintf(stderr, "[ncsy] BMG four-channel resident matrices: %u, pinned grid: %s\n",
                     count, stage_host ? "enabled" : "off");
    }
    if (async_ok) {
        std::vector<ExpDev> h(ents.size());
        for (size_t i = 0; i < ents.size(); ++i) {
            const ExpertEntry& e = ents[i];
            const size_t sl = i / 512;
            ExpDev d{};
            d.ptr = exp_dev[i] ? exp_dev[i] : exp_host[i];
            static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
            if ((abl & 8) && !exp_dev[i]) d.ptr = scratch[0];
            d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
            d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
            d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
            d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
            d.vram = exp_dev[i] ? 1 : 0;
            h[i] = d;
        }
        ed_d = dalloc<ExpDev>(h.size());
        q.memcpy(ed_d, h.data(), h.size() * sizeof(ExpDev)).wait();
        f1_d = dalloc<uint8_t>(128);
        f2_d = dalloc<uint8_t>(128);
        cnt_d = dalloc<unsigned long long>(2);
        q.memset(cnt_d, 0, 16).wait();
    }
    std::fprintf(stderr, "[ncsy] decode MoE: %s | CPU pool: %d threads (%s) | dynamic VRAM cache: %s\n",
                 async_ok ? "no-sync VRAM+pinned"
                          : (cpu_moe_on ? (stage_pinned ? "early-route + qc DMA pinned-stage + AVX2 T=1" : "early-route + concurrent CPU miss overlap")
                                        : "staged GPU copy"),
                 cpu_moe->nthreads, cpu_moe->use_avx2 ? "AVX2+FMA+F16C" : "scalar", dyn_cache ? "on" : "off");
}

void Engine::alloc_state() {
    int gi = 0, di = 0;
    for (size_t bi = 0; bi < lids.size(); ++bi) {
        if (!owns_layer_idx(static_cast<int>(bi))) continue;
        const int lid = lids[bi];
        const std::string pf = "layers." + std::to_string(lid) + ".";
        if (is_gdp_layer(lid)) gdp_idx[lid] = gi++;
        else if (has(pf + "attention.wq.weight")) dsa_idx[lid] = di++;
    }
    for (int i = 0; i < gi; ++i) {
        gdp_S.push_back(dalloc<float>(24 * 64 * 128));
        gdp_prev.push_back(dalloc<float>(3 * 16896));
    }
    kv_stream.clear();
    kv_stream_host_bytes = 0;
    kv_stream_vram_bytes = 0;
    kv_vram_bytes = 0;
    kv_cap_cells = 0;
    kv_k_cap.clear();
    kv_v_cap.clear();
    kv_ik_cap.clear();
    if (kv_stream_on && di > 0) {
        kv_stream.resize(static_cast<size_t>(di));
        bool ok = true;
        for (int i = 0; i < di; ++i) {
            if (!kv_stream[static_cast<size_t>(i)].init_vram(q, o.max_ctx, kv_resident_cells, &kv_stream_vram_bytes)) {
                ok = false;
                break;
            }
            if (!kv_host_lazy) {
                if (!kv_stream[static_cast<size_t>(i)].ensure_host(q, o.max_ctx, 0, &kv_stream_host_bytes)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            if (kv_host_dma) {
                const int stg_rows = std::max(CH, 2048);
                if (!kv_stage.init(q, stg_rows, &kv_stream_vram_bytes)) {
                    std::fprintf(stderr, "[ncsy] [kv-resident] stage alloc failed (%d rows); falling back to direct host stores\n", stg_rows);
                    kv_host_dma = false;
                }
            }
            tracked_bytes += kv_stream_vram_bytes;
            kv_cap_cells = o.max_ctx;
        } else {
            std::fprintf(stderr, "[ncsy] [kv-resident] host/VRAM init failed; gracefully falling back to VRAM KV\n");
            kv_stage.release(q);
            for (auto& ks : kv_stream) ks.release(q);
            kv_stream.clear();
            kv_stream_on = false;
            kv_stream_host_bytes = 0;
            kv_stream_vram_bytes = 0;
        }
    }
    if (!kv_stream_on) {
        const int init_c = kv_grow_on ? std::min(o.max_ctx, kv_grow_init_cells) : o.max_ctx;
        kv_cap_cells = init_c;
        kv_k_cap.assign(static_cast<size_t>(di), init_c);
        kv_v_cap.assign(static_cast<size_t>(di), init_c);
        kv_ik_cap.assign(static_cast<size_t>(di), init_c);
        for (int i = 0; i < di; ++i) {
            kc.push_back(dalloc<uint16_t>(static_cast<size_t>(init_c) * 256));
            vc.push_back(dalloc<uint16_t>(static_cast<size_t>(init_c) * 256));
            ikc.push_back(dalloc<uint16_t>(static_cast<size_t>(init_c) * 128));
        }
        kv_vram_bytes = static_cast<size_t>(di) * static_cast<size_t>(init_c) * kKvLayerRowBytes;
    }
    slots.clear();
    SlotState s0;
    s0.past = 0;
    s0.gdp_S = gdp_S;
    s0.gdp_prev = gdp_prev;
    s0.kc = kc;
    s0.vc = vc;
    s0.ikc = ikc;
    slots.push_back(std::move(s0));
    num_slots = 1;
    bound_slot = 0;
    const size_t C = CH;
    st_a = dalloc<float>(C * 3 * D); st_b = dalloc<float>(C * 3 * D); st_m = dalloc<float>(C * 3 * D);
    xa = dalloc<float>(C * D); xb = dalloc<float>(C * D); xt = dalloc<float>(C * 4096);
    proj = dalloc<float>(C * 18528); co = dalloc<float>(C * 16896);
    qn = dalloc<float>(C * 24 * 128); kn = dalloc<float>(C * 72 * 128); beta = dalloc<float>(C * 72); decay = dalloc<float>(C * 24);
    gout = dalloc<float>(C * 24 * 64); gu = dalloc<float>(C * 1536);
    qd = dalloc<float>(C * 4096); ikr = dalloc<float>(C * 128); ato = dalloc<float>(C * 4096);
    kd_tmp = dalloc<float>(C * 256); vd_tmp = dalloc<float>(C * 256); ik_tmp = dalloc<float>(C * 128);
    glog = dalloc<float>(C * 512); wts = dalloc<float>(C * 10); zin = dalloc<float>(C * 768);
    eo = dalloc<float>(C * 10 * 768); zr = dalloc<float>(C * 768); zn = dalloc<float>(C * 768);
    ur = dalloc<float>(C * 3072); us = dalloc<float>(C * 3072); um = dalloc<float>(C * 3072); uf = dalloc<float>(C * 3072);
    hbuf = dalloc<float>(C * 12288); xin = dalloc<float>(C * 768); obuf = dalloc<float>(C * 768);
    emb = dalloc<float>(C * 3072); hfin = dalloc<float>(C * 3072);
    if (emb_row_bytes > 0) {
        emb_raw_d = dalloc<uint8_t>(C * emb_row_bytes);
        emb_raw_h = halloc<uint8_t>(static_cast<size_t>(std::max(CH, 4096)) * emb_row_bytes);
    }
    logits = dalloc<float>(static_cast<size_t>(64) * V);
    ids_d = dalloc<int32_t>(C); idx_d = dalloc<int32_t>(C * 10); rows_d = dalloc<int32_t>(C * 10); pos_d = dalloc<int32_t>(C * 10);
    am_d = dalloc<int32_t>(16); sel_d = dalloc<int32_t>(C * 2048);
    qin = dalloc<float>(C * 3072); qi = dalloc<float>(C * 512); wi = dalloc<float>(C * 4);
    // Cap temporary Lightning indexer scores buffer at 64 MiB regardless of max_ctx (128K -> 1M+ safe without OOM!)
    {
        const size_t row_bytes = static_cast<size_t>(std::max(1, o.max_ctx)) * sizeof(float);
        const size_t max_rows = std::max<size_t>(1, (64ull << 20) / row_bytes);
        scores_rows = static_cast<int>(std::min<size_t>(C, max_rows));
        scores = dalloc<float>(static_cast<size_t>(scores_rows) * static_cast<size_t>(o.max_ctx));
    }
    dpart = dalloc<float>(8 * 16 * 32 * 258);
    dsc = dalloc<float>(8 * 16 * 2048);
    topk_sc.hist = dalloc<uint32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::BINS);
    topk_sc.meta = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * 8);
    topk_sc.eq_k = dalloc<uint32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * 2048);
    topk_sc.wg_cgt = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.wg_ceq = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.wg_gt_off = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.wg_eq_off = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS) * TopkScratch::MAX_G);
    topk_sc.gt_total = dalloc<int32_t>(static_cast<size_t>(TopkScratch::MAX_ROWS));
    cur = st_a; alt = st_b; st_m_base = st_m;
    if (kv_stream_on) {
        std::fprintf(stderr, "[ncsy] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d, KV=resident %d VRAM/%.1f MiB + %.2f GiB host, scores_rows %d)\n",
                     tracked_bytes / 1073741824.0, o.max_ctx, CH, kv_resident_cells,
                     kv_stream_vram_bytes / 1048576.0, kv_stream_host_bytes / 1073741824.0, scores_rows);
    } else if (kv_grow_on) {
        std::fprintf(stderr, "[ncsy] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d, KV=grow %d/%d cells %.1f MiB, scores_rows %d)\n",
                     tracked_bytes / 1073741824.0, o.max_ctx, CH, kv_cap_cells, o.max_ctx,
                     kv_vram_bytes / 1048576.0, scores_rows);
    } else {
        std::fprintf(stderr, "[ncsy] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d, BF16 KV %.2f GiB, scores_rows %d)\n",
                     tracked_bytes / 1073741824.0, o.max_ctx, CH, kv_vram_bytes / 1073741824.0, scores_rows);
    }
    reset();
}

void Engine::reset() {
    complete_active_promos();
    pending_promos.clear();
    past = 0;
    if (!slots.empty()) slots[static_cast<size_t>(bound_slot)].past = 0;
    kv_stream_high = 0;
    mtp.reset_ring(0);
    for (auto p : gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
    for (auto p : gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
    q.wait();
    qc.wait();
    if (kv_stream_on && kv_host_lazy && kv_stream_host_bytes > 0) {
        for (auto& ks : kv_stream) ks.free_host(q, &kv_stream_host_bytes);
    }
    if (kv_grow_on) kv_grow_shrink_reset();
    for (int r = 0; r < kVring; ++r) vring_used[r] = false;
    vbank_used[0] = vbank_used[1] = false;
    for (int r = 0; r < kPfring; ++r) pf_ring_used[r] = false;
    pf_bank_used[0] = pf_bank_used[1] = false;
    pf_early_active = false;
}

void Engine::alloc_extra_slots() {
    const int want = std::max(1, std::min(o.parallel, kMaxParallel));
    if (want <= 1 || slots.empty()) return;
    // Trunk SYCL command graphs bake slot-0 GDP device pointers; disable when >1 slot is active.
    trunk_graph_on = false;
    const size_t gi = slots[0].gdp_S.size();
    const size_t di = slots[0].kc.size();
    const size_t gdp_bytes = gi * (24ull * 64ull * 128ull + 3ull * 16896ull) * sizeof(float);
    const size_t kv_bytes = di * static_cast<size_t>(o.max_ctx) * (256ull + 256ull + 128ull) * sizeof(uint16_t);
    const size_t per_slot_bytes = gdp_bytes + kv_bytes;
    const double per_slot_gib = static_cast<double>(per_slot_bytes) / 1073741824.0;
    const size_t tracked0 = tracked_bytes;
    int built = 1;
    for (int s = 1; s < want; ++s) {
        double fg = free_gib();
        double avail = fg - o.reserve_gib - 0.25;
        if (o.vram_gib > 0.0) avail = std::min(avail, o.vram_gib - tracked_bytes / 1073741824.0 - 0.25);
        if (per_slot_gib > avail) {
            std::fprintf(stderr, "[ncsy] --parallel %d: slot %d needs %.2f GiB (avail %.2f GiB); clamping to %d slot(s)\n",
                         want, s, per_slot_gib, std::max(0.0, avail), built);
            break;
        }
        SlotState st;
        st.past = 0;
        const size_t tracked_before = tracked_bytes;
        try {
            st.gdp_S.reserve(gi);
            st.gdp_prev.reserve(gi);
            for (size_t i = 0; i < gi; ++i) {
                st.gdp_S.push_back(dalloc<float>(24 * 64 * 128));
                st.gdp_prev.push_back(dalloc<float>(3 * 16896));
            }
            st.kc.reserve(di);
            st.vc.reserve(di);
            st.ikc.reserve(di);
            for (size_t i = 0; i < di; ++i) {
                st.kc.push_back(dalloc<uint16_t>(static_cast<size_t>(o.max_ctx) * 256));
                st.vc.push_back(dalloc<uint16_t>(static_cast<size_t>(o.max_ctx) * 256));
                st.ikc.push_back(dalloc<uint16_t>(static_cast<size_t>(o.max_ctx) * 128));
            }
            for (auto p : st.gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
            for (auto p : st.gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
            q.wait();
            slots.push_back(std::move(st));
            ++built;
        } catch (const std::exception& ex) {
            for (auto p : st.gdp_S) sycl::free(p, q);
            for (auto p : st.gdp_prev) sycl::free(p, q);
            for (auto p : st.kc) sycl::free(p, q);
            for (auto p : st.vc) sycl::free(p, q);
            for (auto p : st.ikc) sycl::free(p, q);
            tracked_bytes = tracked_before;
            std::fprintf(stderr, "[ncsy] --parallel %d: slot %d alloc failed (%s); clamping to %d slot(s)\n",
                         want, s, ex.what(), built);
            break;
        }
    }
    num_slots = built;
    const double extra_gib = static_cast<double>(tracked_bytes - tracked0) / 1073741824.0;
    std::fprintf(stderr, "[ncsy] --parallel %d: %d/%d conversation slot(s) ready (%.2f GiB/slot, %.2f GiB extra VRAM)\n",
                 want, num_slots, want, per_slot_gib, extra_gib);
    if (num_slots < want) {
        std::fprintf(stderr, "[ncsy] --parallel %d: reduce --ctx to fit more concurrent slots\n", want);
    }
    if (mtp.rb_ready) mtp_refresh_rollback_slots(*this);
}

void Engine::bind_slot(int s) {
    if (slots.empty() || s < 0 || s >= static_cast<int>(slots.size())) return;
    if (bound_slot >= 0 && bound_slot < static_cast<int>(slots.size())) {
        slots[static_cast<size_t>(bound_slot)].past = past;
    }
    bound_slot = s;
    const SlotState& st = slots[static_cast<size_t>(s)];
    past = st.past;
    gdp_S = st.gdp_S;
    gdp_prev = st.gdp_prev;
    kc = st.kc;
    vc = st.vc;
    ikc = st.ikc;
}

void Engine::reset_slot(int s) {
    if (slots.empty() || s < 0 || s >= static_cast<int>(slots.size())) return;
    SlotState& st = slots[static_cast<size_t>(s)];
    st.past = 0;
    if (s == bound_slot) past = 0;
    for (auto p : st.gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
    for (auto p : st.gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
    q.wait();
}

bool Engine::trim_one_expert_chunk() {
    for (int ci = static_cast<int>(exp_pool_chunks.size()) - 1; ci >= 0; --ci) {
        ExpPoolChunk& c = exp_pool_chunks[static_cast<size_t>(ci)];
        if (c.trimmed || !c.ptr || c.bytes == 0) continue;
        complete_active_promos();
        pending_promos.clear();
        q.wait();
        qc.wait();
        const uint8_t* lo = c.ptr;
        const uint8_t* hi = c.ptr + c.bytes;
        c.saved_slots.clear();
        int n_evict = 0;
        bool need_pause_async = false;
        std::vector<int> evicted_ids;
        for (auto& kv : vram_classes) {
            const uint32_t cls_key = kv.first;
            auto& vec = kv.second;
            for (size_t si = 0; si < vec.size(); ++si) {
                VramSlot& vs = vec[si];
                if (vs.ptr >= lo && vs.ptr < hi) {
                    const int owner = vs.owner;
                    c.saved_slots.push_back(SavedVramSlot{cls_key, static_cast<int>(si), static_cast<size_t>(vs.ptr - lo), owner});
                    if (owner >= 0) {
                        ExpertEntry& oe = ents[static_cast<size_t>(owner)];
                        if (oe.w1_code == C_E8P4) oe.w1_code = C_E8P;
                        if (oe.w1_code == C_S3K4) oe.w1_code = C_S3K;
                        if (oe.w2_code == C_E8P4) oe.w2_code = C_E8P;
                        if (oe.w2_code == C_S3K4) oe.w2_code = C_S3K;
                        exp_dev[static_cast<size_t>(owner)] = nullptr;
                        exp_slot_idx[static_cast<size_t>(owner)] = -1;
                        exp_miss_cnt[static_cast<size_t>(owner)] = 0;
                        exp_in_promo[static_cast<size_t>(owner)] = 0;
                        if (pool_bytes >= cls_key) pool_bytes -= cls_key;
                        if (n_resident > 0) --n_resident;
                        ++n_evict;
                        evicted_ids.push_back(owner);
                        if (async_ok && !exp_host[static_cast<size_t>(owner)]) need_pause_async = true;
                    }
                    vs.ptr = nullptr;
                    vs.owner = -1;
                }
            }
        }
        if (need_pause_async) {
            kv_grow_paused_async = true;
            kv_grow_prev_cpu_moe = cpu_moe_on;
            async_ok = false;
            cpu_moe_on = true;
        } else if (async_ok && ed_d && !evicted_ids.empty()) {
            std::vector<ExpDev> staged;
            staged.reserve(evicted_ids.size());
            for (int id : evicted_ids) {
                const ExpertEntry& e = ents[static_cast<size_t>(id)];
                const size_t sl = static_cast<size_t>(id / 512);
                ExpDev d{};
                d.ptr = exp_host[static_cast<size_t>(id)];
                d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
                d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
                d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
                d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
                d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
                d.vram = 0;
                staged.push_back(d);
            }
            for (size_t i = 0; i < evicted_ids.size(); ++i) {
                q.memcpy(ed_d + evicted_ids[i], &staged[i], sizeof(ExpDev));
            }
            q.wait();
        }
        sycl::free(c.ptr, q);
        tracked_bytes = (tracked_bytes >= c.bytes) ? (tracked_bytes - c.bytes) : 0;
        c.ptr = nullptr;
        c.trimmed = true;
        std::fprintf(stderr, "[ncsy] [kv-grow] trimmed cold expert chunk #%d (%.1f MiB, %d experts evicted, resident=%d)\n",
                     ci, c.bytes / 1048576.0, n_evict, n_resident);
        return true;
    }
    return false;
}

void Engine::restore_trimmed_expert_chunks() {
    int n_chunks_restored = 0, n_exps_restored = 0;
    size_t bytes_restored = 0;
    bool any_still_trimmed = false;
    std::vector<int> restored_ed_ids;
    std::vector<ExpDev> restored_ed_staged;
    for (size_t ci = 0; ci < exp_pool_chunks.size(); ++ci) {
        ExpPoolChunk& c = exp_pool_chunks[ci];
        if (!c.trimmed) continue;
        if (vram_cap_bytes > 0 && (tracked_bytes + c.bytes) > vram_cap_bytes) {
            any_still_trimmed = true;
            continue;
        }
        uint8_t* p = nullptr;
        try { p = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, c.bytes, q)); } catch (...) { p = nullptr; }
        if (!p) {
            any_still_trimmed = true;
            continue;
        }
        c.ptr = p;
        c.trimmed = false;
        tracked_bytes += c.bytes;
        bytes_restored += c.bytes;
        ++n_chunks_restored;
        for (const SavedVramSlot& sv : c.saved_slots) {
            auto it = vram_classes.find(sv.cls_key);
            if (it == vram_classes.end() || sv.slot_idx < 0 || static_cast<size_t>(sv.slot_idx) >= it->second.size()) continue;
            VramSlot& vs = it->second[static_cast<size_t>(sv.slot_idx)];
            vs.ptr = c.ptr + sv.off;
            if (sv.orig_owner >= 0 && exp_dev[static_cast<size_t>(sv.orig_owner)] == nullptr) {
                const int id = sv.orig_owner;
                const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(id / 512)])
                                          : static_cast<size_t>(ents[static_cast<size_t>(id)].body_bytes);
                if (is_gguf) {
                    if (exp_host[static_cast<size_t>(id)] && exp_host_soa) {
                        q.memcpy(vs.ptr, exp_host[static_cast<size_t>(id)], bb);
                    } else {
                        gguf_stage_expert_host(id, pin[0]);
                        q.memcpy(vs.ptr, pin[0], bb).wait();
                    }
                } else {
                    q.memcpy(vs.ptr, expert_host_ptr(id), bb);
                }
                vs.owner = id;
                vs.last_use = cache_tick;
                vs.hits = 0;
                exp_dev[static_cast<size_t>(id)] = vs.ptr;
                exp_slot_idx[static_cast<size_t>(id)] = sv.slot_idx;
                pool_bytes += sv.cls_key;
                ++n_resident;
                ++n_exps_restored;
                if (ed_d) {
                    const ExpertEntry& e = ents[static_cast<size_t>(id)];
                    const size_t sl = static_cast<size_t>(id / 512);
                    ExpDev d{};
                    d.ptr = vs.ptr;
                    d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
                    d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
                    d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
                    d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
                    d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
                    d.vram = 1;
                    restored_ed_ids.push_back(id);
                    restored_ed_staged.push_back(d);
                }
            } else {
                vs.owner = -1;
            }
        }
        c.saved_slots.clear();
    }
    if (n_chunks_restored > 0) {
        for (size_t i = 0; i < restored_ed_ids.size(); ++i) {
            q.memcpy(ed_d + restored_ed_ids[i], &restored_ed_staged[i], sizeof(ExpDev));
        }
        q.wait();
        if (!any_still_trimmed && kv_grow_paused_async && ed_d) {
            bool all_backed = true;
            for (size_t i = 0; i < ents.size(); ++i) {
                if (!exp_dev[i] && !exp_host[i]) { all_backed = false; break; }
            }
            if (all_backed) {
                async_ok = true;
                cpu_moe_on = kv_grow_prev_cpu_moe;
                kv_grow_paused_async = false;
            }
        }
        std::fprintf(stderr, "[ncsy] [kv-grow] restored %d expert chunks (%.1f MiB, %d experts, resident=%d)\n",
                     n_chunks_restored, bytes_restored / 1048576.0, n_exps_restored, n_resident);
    }
}

bool Engine::kv_ensure_capacity(int need_cells) {
    if (need_cells <= 0) return true;
    if (need_cells > o.max_ctx) return false;
    if (kv_stream_on) return kv_stream_ensure_host(need_cells);
    if (kv_grow_on) return kv_grow_ensure(need_cells);
    return need_cells <= kv_cap_cells;
}

bool Engine::kv_stream_ensure_host(int need_cells) {
    if (!kv_stream_on || kv_stream.empty()) return true;
    if (need_cells > o.max_ctx) return false;
    const int res_c = kv_stream[0].res_cells;
    if (kv_host_lazy && need_cells <= res_c) return true;
    int min_cap = kv_stream[0].host_cap;
    for (const auto& ks : kv_stream) min_cap = std::min(min_cap, ks.host_cap);
    if (need_cells <= min_cap) return true;

    int target = std::max(min_cap, std::max(res_c * 2, 16384));
    while (target < need_cells && target < o.max_ctx) {
        target = (target <= o.max_ctx / 2) ? (target * 2) : o.max_ctx;
    }
    target = std::min(o.max_ctx, std::max(target, (need_cells + 255) & ~255));
    const int exact = std::min(o.max_ctx, (need_cells + 255) & ~255);
    const size_t n_dsa = kv_stream.size();
    if (kv_host_pin_cap > 0) {
        const uint64_t want_b = static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(target) * kKvLayerRowBytes;
        if (want_b > kv_host_pin_cap) {
            const uint64_t exact_b = static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(exact) * kKvLayerRowBytes;
            if (exact_b > kv_host_pin_cap) {
                std::fprintf(stderr, "[ncsy] [kv-resident] need %d cells (%.2f GiB) exceeds safe host pin ceiling (%.2f GiB)\n",
                             need_cells, static_cast<double>(exact_b) / 1073741824.0,
                             static_cast<double>(kv_host_pin_cap) / 1073741824.0);
                return false;
            }
            target = exact;
        }
    }

    auto try_grow_all = [&](int tgt) -> bool {
        for (auto& ks : kv_stream) {
            if (!ks.ensure_host(q, tgt, past, &kv_stream_host_bytes)) return false;
        }
        return true;
    };
    if (!try_grow_all(target)) {
        if (exact < target && try_grow_all(exact)) {
            target = exact;
        } else {
            std::fprintf(stderr, "[ncsy] [kv-resident] pinned host allocation failed for %d cells (non-fatal)\n", need_cells);
            return false;
        }
    }
    std::fprintf(stderr, "[ncsy] [kv-resident] pinned host KV grown to %d cells (%.2f GiB pinned, VRAM window %d cells)\n",
                 target, static_cast<double>(kv_stream_host_bytes) / 1073741824.0, res_c);
    return true;
}

bool Engine::kv_grow_ensure(int need_cells) {
    if (!kv_grow_on || kc.empty()) return need_cells <= kv_cap_cells;
    if (need_cells <= kv_cap_cells) return true;
    if (need_cells > o.max_ctx) return false;

    int target = std::max(kv_cap_cells, kKvGrowMinCells);
    while (target < need_cells && target < o.max_ctx) {
        target = (target <= o.max_ctx / 2) ? (target * 2) : o.max_ctx;
    }
    target = std::min(o.max_ctx, std::max(target, (need_cells + 255) & ~255));
    const int old_cap = kv_cap_cells;

    complete_active_promos();
    pending_promos.clear();
    q.wait();
    qc.wait();

    auto alloc_dev_arr = [&](size_t bytes) -> uint16_t* {
        while (vram_cap_bytes > 0 && (tracked_bytes + bytes) > vram_cap_bytes) {
            if (!trim_one_expert_chunk()) break;
        }
        for (;;) {
            uint16_t* p = nullptr;
            try { p = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, bytes, q)); } catch (...) { p = nullptr; }
            if (p) {
                tracked_bytes += bytes;
                return p;
            }
            if (!trim_one_expert_chunk()) return nullptr;
        }
    };

    auto grow_one = [&](uint16_t*& ptr, int& cap_cur, int dim) -> bool {
        if (cap_cur >= target) return true;
        const size_t row_b = static_cast<size_t>(dim) * sizeof(uint16_t);
        const size_t new_b = static_cast<size_t>(target) * row_b;
        const size_t old_b = static_cast<size_t>(cap_cur) * row_b;
        uint16_t* np = alloc_dev_arr(new_b);
        if (!np) return false;
        if (past > 0 && ptr) {
            const int cp = std::min(past, cap_cur);
            q.memcpy(np, ptr, static_cast<size_t>(cp) * row_b).wait();
        }
        if (ptr) {
            sycl::free(ptr, q);
            tracked_bytes = (tracked_bytes >= old_b) ? (tracked_bytes - old_b) : 0;
            kv_vram_bytes = (kv_vram_bytes >= old_b) ? (kv_vram_bytes - old_b) : 0;
        }
        ptr = np;
        cap_cur = target;
        kv_vram_bytes += new_b;
        return true;
    };

    for (size_t i = 0; i < kc.size(); ++i) {
        if (!grow_one(kc[i], kv_k_cap[i], 256) ||
            !grow_one(vc[i], kv_v_cap[i], 256) ||
            !grow_one(ikc[i], kv_ik_cap[i], 128)) {
            std::fprintf(stderr, "[ncsy] [kv-grow] VRAM OOM growing KV %d -> %d cells at layer %zu\n", old_cap, target, i);
            return false;
        }
    }
    kv_cap_cells = target;
    if (!slots.empty() && bound_slot >= 0 && bound_slot < static_cast<int>(slots.size())) {
        slots[static_cast<size_t>(bound_slot)].kc = kc;
        slots[static_cast<size_t>(bound_slot)].vc = vc;
        slots[static_cast<size_t>(bound_slot)].ikc = ikc;
    }
    std::fprintf(stderr, "[ncsy] [kv-grow] expanded VRAM DSA KV %d -> %d cells (%.1f MiB KV, tracked %.2f GiB)\n",
                 old_cap, kv_cap_cells, kv_vram_bytes / 1048576.0, tracked_bytes / 1073741824.0);
    return true;
}

void Engine::kv_grow_shrink_reset() {
    if (!kv_grow_on || kc.empty()) return;
    const int init_c = std::min(o.max_ctx, kv_grow_init_cells);
    bool need_shrink = false;
    for (size_t i = 0; i < kc.size(); ++i) {
        if (kv_k_cap[i] > init_c || kv_v_cap[i] > init_c || kv_ik_cap[i] > init_c) { need_shrink = true; break; }
    }
    if (!need_shrink) {
        restore_trimmed_expert_chunks();
        return;
    }
    const int old_cap = kv_cap_cells;
    q.wait();
    qc.wait();
    auto shrink_one = [&](uint16_t*& ptr, int& cap_cur, int dim) {
        if (cap_cur <= init_c) return;
        const size_t row_b = static_cast<size_t>(dim) * sizeof(uint16_t);
        const size_t old_b = static_cast<size_t>(cap_cur) * row_b;
        const size_t new_b = static_cast<size_t>(init_c) * row_b;
        if (ptr) {
            sycl::free(ptr, q);
            ptr = nullptr;
            tracked_bytes = (tracked_bytes >= old_b) ? (tracked_bytes - old_b) : 0;
            kv_vram_bytes = (kv_vram_bytes >= old_b) ? (kv_vram_bytes - old_b) : 0;
            cap_cur = 0;
        }
        uint16_t* np = nullptr;
        for (;;) {
            try { np = static_cast<uint16_t*>(sycl::aligned_alloc_device(64, new_b, q)); } catch (...) { np = nullptr; }
            if (np) break;
            if (!trim_one_expert_chunk()) throw std::runtime_error("kv-grow shrink reallocation failed");
        }
        ptr = np;
        cap_cur = init_c;
        tracked_bytes += new_b;
        kv_vram_bytes += new_b;
    };
    for (size_t i = 0; i < kc.size(); ++i) {
        shrink_one(kc[i], kv_k_cap[i], 256);
        shrink_one(vc[i], kv_v_cap[i], 256);
        shrink_one(ikc[i], kv_ik_cap[i], 128);
    }
    kv_cap_cells = init_c;
    if (!slots.empty() && bound_slot >= 0 && bound_slot < static_cast<int>(slots.size())) {
        slots[static_cast<size_t>(bound_slot)].kc = kc;
        slots[static_cast<size_t>(bound_slot)].vc = vc;
        slots[static_cast<size_t>(bound_slot)].ikc = ikc;
    }
    std::fprintf(stderr, "[ncsy] [kv-grow] shrunk VRAM DSA KV %d -> %d cells on reset (%.1f MiB KV)\n",
                 old_cap, kv_cap_cells, kv_vram_bytes / 1048576.0);
    restore_trimmed_expert_chunks();
}

void Engine::kv_stream_rewind(int new_past) {
    if (!kv_stream_on) return;
    if (new_past < kv_stream_high) {
        for (const auto& ks : kv_stream) ks.rewind_ring(q, kv_stream_high, new_past);
        q.wait();
        kv_stream_high = new_past;
    }
}

size_t Engine::pp_bind_arena(uint8_t* base, int C_in, bool bind) {
    const size_t C = static_cast<size_t>(C_in);
    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        off = (off + 255u) & ~static_cast<size_t>(255u);
        uint8_t* p = base ? (base + off) : nullptr;
        off += bytes;
        return p;
    };
    auto bind_ptr = [&](auto*& dst, size_t count) {
        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
        uint8_t* p = take(count * sizeof(Elem));
        if (bind) dst = reinterpret_cast<Elem*>(p);
    };
    bind_ptr(st_a, C * 3 * D);
    bind_ptr(st_b, C * 3 * D);
    bind_ptr(st_m, C * 3 * D);
    if (bind) st_m_base = st_m;
    bind_ptr(xa, C * D); bind_ptr(xb, C * D); bind_ptr(xt, C * 4096);
    bind_ptr(proj, C * 18528); bind_ptr(co, C * 16896);
    bind_ptr(qn, C * 24 * 128); bind_ptr(kn, C * 72 * 128); bind_ptr(beta, C * 72); bind_ptr(decay, C * 24);
    bind_ptr(gout, C * 24 * 64); bind_ptr(gu, C * 1536);
    bind_ptr(qd, C * 4096); bind_ptr(ikr, C * 128); bind_ptr(ato, C * 4096);
    bind_ptr(kd_tmp, C * 256); bind_ptr(vd_tmp, C * 256); bind_ptr(ik_tmp, C * 128);
    bind_ptr(glog, C * 512); bind_ptr(wts, C * 10); bind_ptr(zin, C * 768);
    bind_ptr(eo, C * 10 * 768); bind_ptr(zr, C * 768); bind_ptr(zn, C * 768);
    bind_ptr(ur, C * D); bind_ptr(us, C * D); bind_ptr(um, C * D); bind_ptr(uf, C * D);
    bind_ptr(hbuf, C * 12288); bind_ptr(xin, C * 768); bind_ptr(obuf, C * 768);
    bind_ptr(emb, C * D); bind_ptr(hfin, C * D);
    if (hfin_raw) bind_ptr(hfin_raw, C * D);
    if (emb_row_bytes > 0) bind_ptr(emb_raw_d, C * emb_row_bytes);
    bind_ptr(ids_d, C); bind_ptr(idx_d, C * 10); bind_ptr(rows_d, C * 10); bind_ptr(pos_d, C * 10);
    bind_ptr(sel_d, C * 2048);
    bind_ptr(qin, C * D); bind_ptr(qi, C * 512); bind_ptr(wi, C * 4);
    const size_t tcap = 2 * (C * 10 / 8 + 1100);
    bind_ptr(tiles_d, tcap);
    if (bind) tiles_cap = tcap;
    bind_ptr(y1, C * 10 * 4096);
    bind_ptr(xall, C * 10 * 768);
    bind_ptr(xh, (C + 64) * 4096);
    bind_ptr(xq_all, (C * 10 + 64) * 768);
    bind_ptr(sx_all, (C * 10 + 64) * 12);
    bind_ptr(y1q, (C * 10 + 64) * 4096);
    bind_ptr(y1s, (C * 10 + 64) * 64);
    bind_ptr(xq8, (C + 64) * 12288);
    bind_ptr(sx8, (C + 64) * (12288 / 64));
    bind_ptr(rf1_d, C * 10);
    bind_ptr(rf2_d, C * 10);
    return (off + 255u) & ~static_cast<size_t>(255u);
}

bool Engine::pp_borrow_begin(int prompt_len) {
    if (pp_borrowed || !pp_arena || pp_chunk <= CH || prompt_len < 2048 || all_cb) return false;
    // Adaptive borrow: use 2048 (1.66 GiB, ~65ms restore) for 2K..6K prompts, full 4096 (3.31 GiB, ~130ms) for >= 6K prompts!
    const int eff_chunk = (prompt_len >= 6144) ? pp_chunk : std::min(pp_chunk, 2048);
    if (eff_chunk <= CH) return false;
    const size_t use_bytes = std::min(pp_arena_bytes, pp_bind_arena(nullptr, eff_chunk, false));
    const uint8_t* lo = pp_arena;
    const uint8_t* hi = pp_arena + use_bytes;
    size_t disp_tot = 0, disp_unbacked = 0;
    for (size_t i = 0; i < exp_dev.size(); ++i) {
        if (exp_dev[i] >= lo && exp_dev[i] < hi) {
            ++disp_tot;
            if (!exp_host[i] && !exp_page[i]) ++disp_unbacked;
        }
    }
    // Never borrow tail VRAM experts if they lack host RAM backing (would convert VRAM hits into SSD reads!)
    if (disp_tot > 0 && disp_unbacked * 4 > disp_tot) return false;
    complete_active_promos();
    q.wait();
    for (int r = 0; r < kPfring; ++r) pf_ring_used[r] = false;
    pf_bank_used[0] = pf_bank_used[1] = false;
    pf_early_active = false;

    pp_saved_exps.clear();
    for (size_t i = 0; i < exp_dev.size(); ++i) {
        if (exp_dev[i] >= lo && exp_dev[i] < hi) {
            pp_saved_exps.push_back({static_cast<int>(i), exp_dev[i]});
            exp_dev[i] = nullptr;
        }
    }
    pp_saved = PpSavedPtrs{
        CH, tiles_cap,
        st_a, st_b, st_m, st_m_base, xa, xb, xt, proj, co, qn, kn, beta, decay, gout, gu,
        qd, ikr, ato, kd_tmp, vd_tmp, ik_tmp, glog, wts, zin, eo, zr, zn,
        ur, us, um, uf, hbuf, xin, obuf, emb, hfin, hfin_raw, qin, qi, wi,
        y1, xall, sx_all, y1s, sx8,
        xh, xq_all, y1q, xq8,
        ids_d, idx_d, rows_d, pos_d, sel_d,
        rf1_d, rf2_d, emb_raw_d, tiles_d
    };
    pp_bind_arena(pp_arena, eff_chunk, true);
    CH = eff_chunk;
    cur = st_a;
    alt = st_b;
    pp_borrowed = true;
    return true;
}

void Engine::pp_borrow_end() {
    if (!pp_borrowed) return;
    q.wait();
    for (int r = 0; r < kPfring; ++r) pf_ring_used[r] = false;
    pf_bank_used[0] = pf_bank_used[1] = false;
    pf_early_active = false;

    CH = pp_saved.CH;
    tiles_cap = pp_saved.tiles_cap;
    st_a = pp_saved.st_a; st_b = pp_saved.st_b; st_m = pp_saved.st_m; st_m_base = pp_saved.st_m_base;
    xa = pp_saved.xa; xb = pp_saved.xb; xt = pp_saved.xt; proj = pp_saved.proj; co = pp_saved.co;
    qn = pp_saved.qn; kn = pp_saved.kn; beta = pp_saved.beta; decay = pp_saved.decay; gout = pp_saved.gout; gu = pp_saved.gu;
    qd = pp_saved.qd; ikr = pp_saved.ikr; ato = pp_saved.ato;
    kd_tmp = pp_saved.kd_tmp; vd_tmp = pp_saved.vd_tmp; ik_tmp = pp_saved.ik_tmp;
    glog = pp_saved.glog; wts = pp_saved.wts; zin = pp_saved.zin; eo = pp_saved.eo; zr = pp_saved.zr; zn = pp_saved.zn;
    ur = pp_saved.ur; us = pp_saved.us; um = pp_saved.um; uf = pp_saved.uf;
    hbuf = pp_saved.hbuf; xin = pp_saved.xin; obuf = pp_saved.obuf;
    emb = pp_saved.emb; hfin = pp_saved.hfin; hfin_raw = pp_saved.hfin_raw;
    qin = pp_saved.qin; qi = pp_saved.qi; wi = pp_saved.wi;
    y1 = pp_saved.y1; xall = pp_saved.xall; sx_all = pp_saved.sx_all; y1s = pp_saved.y1s; sx8 = pp_saved.sx8;
    xh = pp_saved.xh; xq_all = pp_saved.xq_all; y1q = pp_saved.y1q; xq8 = pp_saved.xq8;
    ids_d = pp_saved.ids_d; idx_d = pp_saved.idx_d; rows_d = pp_saved.rows_d; pos_d = pp_saved.pos_d; sel_d = pp_saved.sel_d;
    rf1_d = pp_saved.rf1_d; rf2_d = pp_saved.rf2_d; emb_raw_d = pp_saved.emb_raw_d; tiles_d = pp_saved.tiles_d;
    cur = st_a;
    alt = st_b;
    pp_borrowed = false;

    // Restore all displaced tail VRAM experts back to their exact original addresses:
    // shadow-pinned experts DMA directly via qc.memcpy() (zero CPU copy, zero disk IO!); others use 2-bank pinned staging!
    const double tr0 = now_s();
    size_t restored_bytes = 0;
    const size_t n = pp_saved_exps.size();
    const int kHalf = kScratch / 2;
    sycl::event bank_ev[2];
    bool bank_used[2] = {false, false};
    int b = 0;
    std::vector<std::pair<int, uint8_t*>> non_pin;
    for (const auto& pr : pp_saved_exps) {
        const int ei = pr.first;
        uint8_t* dst = pr.second;
        if (exp_host[ei]) {
            const size_t bb = ents[ei].body_bytes;
            qc.memcpy(dst, exp_host[ei], bb);
            exp_dev[ei] = dst;
            restored_bytes += bb;
        } else {
            non_pin.push_back(pr);
        }
    }
    const size_t nn = non_pin.size();
    for (size_t i0 = 0; i0 < nn; i0 += static_cast<size_t>(kHalf)) {
        const size_t cnt = std::min<size_t>(static_cast<size_t>(kHalf), nn - i0);
        if (bank_used[b]) bank_ev[b].wait();
        pool->run(static_cast<int>(cnt), [&](int k) {
            const int ei = non_pin[i0 + static_cast<size_t>(k)].first;
            std::memcpy(pin[b * kHalf + k], expert_host_ptr(ei), ents[ei].body_bytes);
        });
        for (size_t k = 0; k < cnt; ++k) {
            const int ei = non_pin[i0 + k].first;
            uint8_t* dst = non_pin[i0 + k].second;
            const size_t bb = ents[ei].body_bytes;
            bank_ev[b] = qc.memcpy(dst, pin[b * kHalf + static_cast<int>(k)], bb);
            exp_dev[ei] = dst;
            restored_bytes += bb;
        }
        bank_used[b] = true;
        b ^= 1;
    }
    qc.wait();
    pp_saved_exps.clear();
    if (restored_bytes > 0) {
        std::fprintf(stderr, "[ncsy] [pp-pool] restored %zu experts (%.2f GiB, %zu direct-pinned) in %.0fms\n",
                     n, restored_bytes / 1073741824.0, n - nn, (now_s() - tr0) * 1000.0);
    }
}

uint8_t* Engine::expert_slab(int slot, int e, const ExpertEntry*& en, int scratch_slot) {
    const int i = slot * 512 + e;
    en = &ents[i];
    if (exp_dev[i]) { ++n_hit; return exp_dev[i]; }
    ++n_miss;
    if (scratch_slot < 0) { scratch_slot = scratch_next; scratch_next = (scratch_next + 1) % 2; }
    uint8_t* d = scratch[scratch_slot];
    q.memcpy(d, sec4 + en->body_off, en->body_bytes);
    return d;
}

static void coeffs(const Engine& E, const std::string& pf_read, const std::string& pf_w, const std::string& pf_r, float a[3], float w[3], float g[3]) {
    if (E.is_gguf) {
        for (int s = 0; s < 3; ++s) {
            a[s] = E.hostf(pf_read, s);
            w[s] = E.hostf(pf_w, s);
            g[s] = E.hostf(pf_r, s);
        }
        return;
    }
    for (int s = 0; s < 3; ++s) {
        a[s] = static_cast<float>(sigm(E.hostf(pf_read, s)));
        w[s] = static_cast<float>(2.0 * sigm(E.hostf(pf_w, s)));
        g[s] = static_cast<float>(1.0 - 0.1 * sigm(-E.hostf(pf_r, s)));
    }
}

// GEMV on a trunk tensor, with the FWHT of the activations (done in place on X) when the tensor stores rotated weights
#define GEMV_T(tn, X, Y, M)                                                                         \
    do {                                                                                            \
        const Tensor& _t = T(tn);                                                                   \
        if (_t.fwht) fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128));                       \
        mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                   \
    } while (0)

static const int g_abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;  // timing experiments only (wrong output)

