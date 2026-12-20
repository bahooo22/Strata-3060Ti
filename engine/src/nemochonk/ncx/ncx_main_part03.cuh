// ncx: ncx_main_part03.cuh - part 03 of the ncx_main split
void Engine::alloc_row_scratch(size_t T) {
    d_emb_raw = dalloc<uint8_t>(T * emb_row_bytes);
    d_streams = dalloc<float>(T * R * H);
    d_ids = dalloc<int>(T);
    d_emb = dalloc<bf16>(T * H);
    d_normed = dalloc<bf16>(T * H);
    d_shortcut = dalloc<bf16>(T * H);
    d_mixer = dalloc<bf16>(T * H);
    d_ffn_in = dalloc<bf16>(T * H);
    d_ffn_out = dalloc<bf16>(T * H);
    d_shared_out = dalloc<bf16>(T * H);
    d_routed_out = dalloc<bf16>(T * H);
    d_shared_inter = dalloc<bf16>(T * IDIM);
    d_dense_inter = dalloc<bf16>(T * 12288);
    d_gdp_fused = dalloc<bf16>(T * GDP_FUSED);
    d_gdp_q = dalloc<bf16>(T * DQ);
    d_gdp_k = dalloc<bf16>(T * DK);
    d_gdp_v = dalloc<bf16>(T * DV);
    d_gdp_qc = dalloc<bf16>(T * DQ);
    d_gdp_kc = dalloc<bf16>(T * DK);
    d_gdp_vc = dalloc<bf16>(T * DV);
    d_gdp_gate = dalloc<bf16>(T * DG);
    d_gdp_decay = dalloc<bf16>(T * DD);
    d_gdp_beta = dalloc<bf16>(T * DB);
    d_gdp_o = dalloc<bf16>(T * DG);
    d_gdp_onorm = dalloc<bf16>(T * DG);
    d_dsa_q = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
    d_dsa_k = dalloc<bf16>(T * ATT_HD);
    d_dsa_v = dalloc<bf16>(T * ATT_HD);
    d_dsa_o = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
    d_idx_qin = dalloc<bf16>(T * H);
    d_idx_q = dalloc<bf16>(T * IDX_HEADS * IDX_HD);
    d_idx_k = dalloc<bf16>(T * IDX_HD);
    d_idx_kn = dalloc<bf16>(T * IDX_HD);
    d_idx_w = dalloc<bf16>(T * IDX_HEADS);
    d_idx_topk = dalloc<int32_t>(T * DSA_TOPK);
    const size_t split_slots = std::max<size_t>(T, 256);  // nc-fastmtp: a decode window of up to 8 rows runs 32 splits each
    d_split_o = dalloc<float>(split_slots * ATT_HEADS * ATT_HD);
    d_split_ml = dalloc<float>(split_slots * ATT_HEADS * 2);
    d_router = dalloc<float>(T * NEXP);
    d_topk_ids = dalloc<int32_t>(T * TOPK);
    d_topk_wts = dalloc<float>(T * TOPK);
    d_latent = dalloc<bf16>(T * LAT);
    d_zroute = dalloc<bf16>(T * LAT);
    d_znorm = dalloc<bf16>(T * LAT);
    xs.zp = dalloc<float>(T * LAT);
    xs.zh = dalloc<float>(T * LAT);
    xs.h = dalloc<float>(T * TOPK * IDIM);
    xs.a = dalloc<float>(T * TOPK * IDIM);
    xs.y = dalloc<float>(T * TOPK * LAT);
    xs.aq = dalloc<int8_t>((size_t)T * TOPK * 8192);
    xs.as = dalloc<float>((size_t)T * TOPK * 32);
    d_final_h = dalloc<bf16>(T * H);
    d_pairs = dalloc<int>(T * TOPK);
}

// ---------------------------------------------------------------------------------------------
// Routed-expert storage: FULL (exact copy of Section 4 in VRAM) when the budget allows, else a POOL of uniform slots.
// ---------------------------------------------------------------------------------------------
void Engine::setup_experts() {
    if (peer_dev >= 0) { setup_experts_peer(); return; }
    const double t0 = now_s();
    const size_t total_experts = pack.experts.size();
    const uint64_t n4 = pack.sec_len[4];
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    const size_t reserve = (size_t)(acfg.reserve_gib * 1073741824.0) + (size_t)((vision_gib_plan + mtp_gib_plan) * 1073741824.0);
    const size_t avail = budget_total > used_now + reserve ? budget_total - used_now - reserve : 0;
    uint32_t max_slab = 0;
    for (auto& x : pack.experts) max_slab = std::max(max_slab, x.bytes);
    tier.slot_bytes = max_slab;
    tier.full = (n4 + (64ull << 20) <= avail);
    // the table of every slab
    std::vector<ncx::ExpDesc> tab(total_experts);
    auto fix_flags = [&](const ncx::Expert& x) {
        // The real pack sets flags=3 on EVERY slab, MXFP4 included, but the MXFP4 slabs are the untouched native
        // checkpoint experts (stage3_qat_summary.mxfp4_slabs_bit_exact_untouched) and the pack's Python reference
        // never applies FWHT to them: only the S*_K / S2_E8P sides are rotated.
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    for (size_t i = 0; i < total_experts; ++i) {
        const ncx::Expert& x = pack.experts[i];
        tab[i].base = nullptr;
        tab[i].w2off = x.w2off;
        tab[i].c1 = x.c1;
        tab[i].c2 = x.c2;
        tab[i].flags = fix_flags(x);
    }
    h_tab_meta = tab;
    if (tier.full) {
        planned_bytes = used_now + n4;
        d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
        // sequential large pread() into pinned buffers by 4 threads, each with its own stream (disk read overlaps the copy)
        {
            const size_t CH = 128ull << 20;
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<uint64_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, CH));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const uint64_t o = next.fetch_add(CH);
                        if (o >= n4) break;
                        const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                        if (!pack.pread_all(hb, pack.sec_off[4] + o, n)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + o, hb, n, cudaMemcpyHostToDevice, s2));
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
        }
        for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + (pack.experts[i].off - pack.sec_off[4]);
        d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
        return;
    }
    // ---- POOL ----
    // Exact-size packing: the hot slots are as large as the slab of the expert seeded into them (the pack mixes slab sizes from
    // 1680 to 3264 KiB), the scratch slots used by prefill batches stay uniform at the largest size.
    const size_t pool_bytes = avail & ~(size_t)16383;
    const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);  // slots of the largest size that would fit
    if (neq < 24) { std::fprintf(stderr, "[ncx] VRAM budget too small for the expert pool (%d slots)\n", neq); std::exit(6); }
    tier.nscratch = std::min(std::max(acfg.scratch_min, neq / std::max(1, acfg.scratch_div)), acfg.scratch_max);
    tier.nscratch = std::min(tier.nscratch, neq / 2);
    std::vector<int> order(total_experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });
    const size_t hot_bytes = pool_bytes - (size_t)tier.nscratch * tier.slot_bytes;
    {
        size_t off = 0;
        int nh = 0;
        for (int g : order) {
            const uint32_t b = pack.experts[(size_t)g].bytes;
            if (off + b > hot_bytes) break;
            tier.slot_off.push_back(off);
            tier.slot_cap.push_back(b);
            off += b;
            ++nh;
        }
        tier.nhot = nh;
        for (int i = 0; i < tier.nscratch; ++i) {
            tier.slot_off.push_back(off);
            tier.slot_cap.push_back(tier.slot_bytes);
            off += tier.slot_bytes;
        }
        tier.nslots = nh + tier.nscratch;
    }
    planned_bytes = used_now + pool_bytes;
    tier.d_pool = dalloc<uint8_t>(pool_bytes, &bytes_experts);
    tier.slot_g.assign((size_t)tier.nslots, -1);
    tier.last.assign((size_t)tier.nslots, 0);
    tier.res.assign(total_experts, -1);
    tier.pin_off.assign(total_experts, -1);
    tier.miss_heat.assign(total_experts, 0);
    tier.heat.assign(total_experts, 0.f);
    for (size_t i = 0; i < total_experts; ++i) tier.heat[i] = std::max(0.25f, pack.experts[i].p_hit * 2560.0f);  // expected uses per 256 rows: 10 routed of 512 per row, p_hit normalised to 1 per layer
    CK(cudaStreamCreateWithFlags(&stc, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_copy, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) { CK(cudaEventCreateWithFlags(&ev_cp[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming)); }
    {
        int thr = cpu_threads;
        if (thr < 0) thr = (std::thread::hardware_concurrency() >= 16) ? (int)std::min<unsigned>(16, std::thread::hardware_concurrency() / 2) : 0;
        if (cpu_threads < 0 && thr == 0 && acfg.cpu_on_pool_frac > 0 && (double)tier.nslots < acfg.cpu_on_pool_frac * (double)total_experts) thr = (int)std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency()));  // sp-fleet: Turing with a small pool
#if defined(STRATA_USE_HIP)
        // AMD / HIP: computing misses on the CPU only pays when the host link is slow. Measured on the R9700 (PCIe 5.0 x16, 28 GB/s pinned H2D):
        // decode 51.4 tok/s with the CPU pool off, 41.7 with 4 threads, 35.6 with 10 (a 3.2 MiB slab copy is ~0.12 ms, cheaper than a CPU expert).
        // Probe the pinned H2D bandwidth (3 x 32 MiB, host clock) and keep the CPU pool off at >= 20 GB/s. NCX_CPU_EXPERTS=<n> overrides.
        if (thr > 0 && std::getenv("NCX_CPU_EXPERTS") == nullptr && cpu_threads < 0) {
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t pb = 32u << 20;
            if (cudaMallocHost(&hp, pb) == cudaSuccess && cudaMalloc(&dp, pb) == cudaSuccess) {
                cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                cudaStreamSynchronize(st);
                const double t0 = now_s();
                for (int r = 0; r < 3; ++r) cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                cudaStreamSynchronize(st);
                const double gbs = 3.0 * pb / (now_s() - t0) / 1e9;
                std::fprintf(stderr, "[ncx] pinned H2D probe: %.1f GB/s%s\n", gbs, gbs >= 20.0 ? " -> CPU expert pool off (copy the slab instead)" : "");
                if (gbs >= 20.0) thr = 0;
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
            (void)cudaGetLastError();
        }
#endif
        // Ampere class: when the pool already holds a large share of the experts the PCIe copy path is faster than computing the misses on the CPU (3090: 90.7 vs 83.7-85.5 tok/s)
        if (cpu_threads < 0 && acfg.cpu_off_pool_frac > 0 && (double)tier.nslots >= acfg.cpu_off_pool_frac * (double)total_experts) thr = 0;
        if (cpu_threads < 0 && thr > 0 && !std::getenv("NCX_CPU_EXPERTS")) {
            // nc-vast: computing a miss on the CPU only pays when the host link is slow. On a fast link (PCIe 4 x16 / 5 x8 and up, measured
            // 22-57 GB/s: 5090, 5080, 5070 Ti, 5070, 4090, 3090 x16) copying the slab beats the CPU GEMV (4090: 93 vs 63 tok/s with the CPU path);
            // on PCIe 3 / x8 PCIe 4 (10-15 GB/s: 4070 Ti, 5060 Ti, 3090 x8) the CPU path wins by 7-13%.
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t nb = (size_t)256 << 20;
            if (acfg.cpu_off_link_gbs > 0 && cudaMallocHost(&hp, nb) == cudaSuccess && cudaMalloc(&dp, nb) == cudaSuccess) {
                cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                double best = 1e9;  // best of 5 copies: the link capability, not a momentary stall
                for (int r = 0; r < 5; ++r) {
                    const double tb = now_s();
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    best = std::min(best, now_s() - tb);
                }
                link_gbs = (double)nb / best / 1e9;
                const bool fast_link = link_gbs >= acfg.cpu_off_link_gbs;
                // sp-itl: a fast link no longer switches the CPU experts off by itself: the CPU path is timed against the copy path once the pinned RAM tier exists (below)
                if (fast_link && !(std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0)) cpu_calib = true;
                else if (fast_link) thr = 0;
                else cpu_admit = 2;  // slow link: promote an expert into VRAM after the 2nd CPU-served miss (3 -> 2: +4% 5060 Ti, +5% 4070 Ti)
                std::fprintf(stderr, "[ncx] host link %.1f GB/s (pinned H2D): CPU experts %s (off at >= %.0f GB/s)\n", link_gbs, cpu_calib ? "to be timed against the copy path" : thr > 0 ? "on" : "off", acfg.cpu_off_link_gbs);
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
        }
        if (const char* v = std::getenv("NCX_CPU_EXPERTS")) thr = std::atoi(v);
        if (const char* v = std::getenv("NCX_CPU_ADMIT")) cpu_admit = std::max(1, std::atoi(v));
        if (thr > 0) {
            cpool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
            h_lat.assign((size_t)Tmax * LAT, 0);
            h_zf.assign((size_t)Tmax * LAT, 0.f);
            h_ycpu.assign((size_t)Tmax * TOPK * LAT, 0.f);
#if defined(STRATA_USE_HIP)
            // pageable cudaMemcpyAsync is synchronous on HIP: the host would drain the stream at every CPU-expert copy. Pin the vectors (they are never resized).
            (void)cudaHostRegister(h_lat.data(), h_lat.size() * 2, cudaHostRegisterPortable);
            (void)cudaHostRegister(h_ycpu.data(), h_ycpu.size() * 4, cudaHostRegisterPortable);
#endif
            d_ycpu = dalloc<float>((size_t)Tmax * TOPK * LAT);
            d_cpidx = dalloc<int>((size_t)Tmax * TOPK);
            if (cpu_mapped) {
                const size_t nm = (size_t)6 * TOPK;
                if (cudaHostAlloc((void**)&h_ycpu_m, nm * LAT * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_ycpu_m, h_ycpu_m, 0) != cudaSuccess ||
                    cudaHostAlloc((void**)&h_cpidx_m, nm * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_cpidx_m, h_cpidx_m, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    cpu_mapped = false;
                }
            }
            std::fprintf(stderr, "[ncx] CPU experts: %d threads (%s), misses of decode steps are computed in place from RAM; promotion after %d misses\n", thr, cpool->isa(), cpu_admit);
        }
    }
    // pinned host copy of the hottest slabs (RAM tier); the rest is read from the mmap'd pack (page cache / SSD)
    {
        double ram_budget_gib = ram_gib;
        if (ram_budget_gib < 0) {
            const double avail_gib = ncx_host_avail_bytes() / 1073741824.0;
            // owner policy 12-19: "Full performance" keeps 2 GiB of RAM free (the host passes --ram-gib itself for "Leave room for my work", 20% of RAM free)
            const double keep_gib = std::getenv("NCX_RAM_KEEP_GIB") ? std::atof(std::getenv("NCX_RAM_KEEP_GIB")) : 2.0;
            ram_budget_gib = std::max(0.0, avail_gib - keep_gib);
#if defined(_WIN32)
            // Windows APU (Strix Halo, 890M): the GPU memory IS system RAM, a pinned tier next to the GPU's own share would starve the machine (it hung once).
            // Auto = no pinned tier there (the old behaviour); an explicit --ram-gib still wins.
            if (arch.integrated && !std::getenv("NCX_UMA_RAM_TIER")) ram_budget_gib = 0;
#endif
        }
        uint64_t budget = (uint64_t)(ram_budget_gib * 1073741824.0);
        uint64_t off = 0;
        std::vector<int> pinned;
        for (int g : order) {
            if (off + pack.experts[(size_t)g].bytes > budget) break;
            tier.pin_off[(size_t)g] = (int64_t)off;
            off += pack.experts[(size_t)g].bytes;
            pinned.push_back(g);
        }
        tier.pin_bytes = off;
        if (off > 0) {
            CK(cudaMallocHost(&tier.h_pin, (size_t)off));
            const int nth = 16;
            std::vector<std::thread> th;
            for (int t = 0; t < nth; ++t)
                th.emplace_back([&, t]() {
                    for (size_t i = (size_t)t; i < pinned.size(); i += nth) {
                        const ncx::Expert& x = pack.experts[(size_t)pinned[i]];
                        if (!pack.pread_all(tier.h_pin + tier.pin_off[(size_t)pinned[i]], x.off, x.bytes)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                    }
                });
            for (auto& x : th) x.join();
        }
    }
    if (cpu_calib && cpool) {
        // sp-itl: time the CPU path on real pinned slabs: a layer of a decode step misses ~2-4 experts; compare the wall time of NJ jobs (all threads, the same
        // submit/wait the layer step uses) with NJ slab copies over the measured link. The CPU path stays on if it is not slower than the copies it replaces.
        const int NJ = 3;
        std::vector<int> pick;
        for (size_t i = order.size(); i-- > 0 && (int)pick.size() < 4 * NJ;) if (tier.pin_off[(size_t)order[i]] >= 0 && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
        if ((int)pick.size() >= NJ) {
            std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
            for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
            std::vector<double> ts;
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
                const double dtc = now_s() - t0c;
                if (rep >= 8) ts.push_back(dtc);  // the first reps wake the threads and touch the slabs
            }
            std::sort(ts.begin(), ts.end());
            const double t_cpu = ts[ts.size() / 2];
            const double t_copy = bytes / (link_gbs * 1e9);
            const bool keep = t_cpu <= cpu_calib_ratio * t_copy;
            std::fprintf(stderr, "[ncx] CPU expert timing: %d jobs %.0f us (median of %zu) vs %d slab copies %.0f us (%.1f MiB at %.1f GB/s): CPU experts %s (keep if <= %.2f x copy)\n", NJ, 1e6 * t_cpu, ts.size(), NJ,
                         1e6 * t_copy, bytes / 1048576.0, link_gbs, keep ? "ON" : "OFF", cpu_calib_ratio);
            if (!keep) cpool.reset();
        } else cpool.reset();
    }
    // seed the hot slots (everything but the scratch region) in descending prior order
    const int hot_slots = tier.nhot;
    for (int s = 0; s < hot_slots && s < (int)order.size(); ++s) fetch_expert(order[(size_t)s], s), tier.res[(size_t)order[(size_t)s]] = s, tier.slot_g[(size_t)s] = order[(size_t)s], tier.last[(size_t)s] = 1;
    CK(cudaStreamSynchronize(st));
    tab_dirty.assign(total_experts / NEXP, 0);
    if (early_on && !peer) {
        d_tab_all = dalloc<ncx::ExpDesc>(total_experts);
        h_tab_all.assign(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        for (size_t sl = 0; sl < total_experts / NEXP; ++sl) tab_build_layer((int)sl);
        CK(cudaMemcpy(d_tab_all, h_tab_all.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    std::fprintf(stderr, "[ncx] experts: POOL %d exact-size hot slots + %d scratch x %.2f MiB (%.2f GiB VRAM), pinned RAM %.2f GiB, seeded %d hot experts in %.1fs\n", tier.nhot, tier.nscratch,
                 tier.slot_bytes / 1048576.0, pool_bytes / 1073741824.0, tier.pin_bytes / 1073741824.0, std::min(hot_slots, (int)order.size()),
                 now_s() - t0);
}

// sp-pp-pool: borrow the row scratch of a big prefill chunk from the coldest hot expert slots (see the members of Engine). Returns the chunk the caller should use.
int Engine::pp_begin(int n_tokens, int tmax) {
    if (pp_on) return pp_T;
    if (!std::getenv("NCX_PP_CHUNK") && (double)arch.vram_bytes < 10.5 * 1073741824.0) return tmax;  // sp-pp: the chunk-shrink logic was never run on an 8 GiB card (3070 etc.): cards under ~12 GB nominal keep the old prefill
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || pp_max <= tmax || n_tokens <= tmax || peer || !taps_dir.empty() || sub_cb || tier.nhot < 8) return tmax;
    static const double frac = std::getenv("NCX_PP_FRAC") ? std::atof(std::getenv("NCX_PP_FRAC")) : 0.8;  // at most this share of the hot region is borrowed
    const size_t hot_end = tier.slot_off[(size_t)tier.nhot - 1] + tier.slot_cap[(size_t)tier.nhot - 1];
    static const int stage_n = std::getenv("NCX_PP_STAGE") ? std::atoi(std::getenv("NCX_PP_STAGE")) : 64;  // extra uniform staging slots for the missing experts of a layer
    const size_t extra = (size_t)std::max(0, stage_n) * tier.slot_bytes;
    int T = std::min(pp_max, n_tokens);
    size_t need = 0;
    pp_saved.clear();
    row_ptrs([&](auto& q) { pp_saved.push_back((void*)q); });  // the counting pass below assigns nullptr to the members: put the real ones back right after it
    for (;;) {
        dmode = 1; arena_used = 0;
        alloc_row_scratch((size_t)T);
        dmode = 0;
        need = arena_used + 512 + extra;
        if ((double)need <= frac * (double)hot_end || T <= 2 * tmax) break;
        T = std::max(2 * tmax, (T * 3 / 4) & ~63);
    }
    { size_t i = 0; row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; }); }
    if (T <= tmax || (double)need > frac * (double)hot_end) return tmax;
    int k = tier.nhot - 1;  // evict the tail slots [k, nhot): the largest k whose tail holds the arena
    while (k > 0 && hot_end - ((tier.slot_off[(size_t)k] + 255) & ~(size_t)255) < need) --k;
    const size_t start = (tier.slot_off[(size_t)k] + 255) & ~(size_t)255;
    if (hot_end - start < need) return tmax;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    pp_ev.clear();
    for (int s = k; s < tier.nhot; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) { pp_ev.push_back({s, g, tier.last[(size_t)s]}); tier.res[(size_t)g] = -1; tier.slot_g[(size_t)s] = -1; }
    }
    pp_evicted = tier.nhot - k;
    pp_old_nslots = tier.nslots;
    pp_old_nscratch = tier.nscratch;
    for (int i = 0; i < std::max(0, stage_n); ++i) {  // the staging slots are appended to the scratch region (uniform, never kept)
        tier.slot_off.push_back(start + (size_t)i * tier.slot_bytes);
        tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
        tier.slot_g.push_back(-1);
        tier.last.push_back(0);
    }
    tier.nslots += std::max(0, stage_n);
    tier.nscratch += std::max(0, stage_n);
    d_arena = tier.d_pool + start + extra;
    arena_cap = hot_end - start - extra;
    arena_used = 0;
    dmode = 2;
    alloc_row_scratch((size_t)T);
    dmode = 0;
    pp_arena_bytes = arena_used;
    pp_on = true;
    pp_T = T;
    Tcap = T;
    pp_t_begin = now_s();
    pp_fb0 = tier.fetch_bytes;
    pp_miss0 = (long)tier.misses;
    std::fprintf(stderr, "[pp-pool] prefill chunk %d (decode chunk %d): %.2f GiB of row scratch borrowed from %d hot slots (%d experts evicted, %.0f%% of the hot region), %.0f ms\n", T, tmax,
                 pp_arena_bytes / 1073741824.0, pp_evicted, (int)pp_ev.size(), 100.0 * (double)(hot_end - start) / (double)hot_end, 1e3 * (now_s() - t0));
    std::fprintf(stderr, "[pp-pool] + %d staging slots (%.2f GiB), scratch region now %d slots\n", std::max(0, stage_n), (double)extra / 1073741824.0, tier.nscratch);
    return T;
}

// give the slots back: the evicted experts are copied into the very same slots, the small row scratch is current again
void Engine::pp_end() {
    if (!pp_on) return;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    const double pf_s = now_s() - pp_t_begin;
    const double pf_gib = (double)(tier.fetch_bytes - pp_fb0) / 1073741824.0;
    size_t i = 0;
    row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; });
    d_arena = nullptr;
    pp_on = false;
    Tcap = Tmax;
    CK(cudaStreamSynchronize(stc));
    tier.slot_off.resize((size_t)pp_old_nslots);
    tier.slot_cap.resize((size_t)pp_old_nslots);
    tier.slot_g.resize((size_t)pp_old_nslots);
    tier.last.resize((size_t)pp_old_nslots);
    tier.nslots = pp_old_nslots;
    tier.nscratch = pp_old_nscratch;
    const size_t fb = tier.fetch_bytes;
    for (const PPEvict& v : pp_ev) {
        fetch_expert(v.g, v.slot, stc);
        tier.res[(size_t)v.g] = v.slot;
        tier.slot_g[(size_t)v.slot] = v.g;
        tier.last[(size_t)v.slot] = v.last;
    }
    tier.fetch_bytes = fb;
    CK(cudaEventRecord(ev_copy, stc));
    CK(cudaStreamWaitEvent(st, ev_copy, 0));  // everything queued on the compute stream from here on sees the restored slots
    pp_t_end = now_s();
    std::fprintf(stderr, "[pp-pool] restored %zu experts into their hot slots, %.0f ms issue (prefill %.2fs since begin)\n", pp_ev.size(), 1e3 * (now_s() - t0), pp_t_end - pp_t_begin);
    std::fprintf(stderr, "[pp-pool] PCIe during the prefill: %.2f GiB of expert slabs uploaded in %.2fs = %.2f GiB/s (%.2f GB/s) average, %ld expert copies\n", pf_gib, pf_s, pf_gib / pf_s, pf_gib * 1.073741824 / pf_s, (long)tier.misses - pp_miss0);
    pp_ev.clear();
}

void Engine::fetch_expert(int g, int slot, cudaStream_t cs) {
    if (!cs) cs = st;
    const ncx::Expert& x = pack.experts[(size_t)g];
    const uint8_t* src;
    if (tier.pin_off[(size_t)g] >= 0) src = tier.h_pin + tier.pin_off[(size_t)g];
    else {
        // not in the pinned RAM tier: read the slab from the pack (page cache or SSD) through a pinned staging ring
        ++tier.ssd_reads;
        if (!tier.h_stage) {
            tier.h_stage = (uint8_t*)nullptr;
            CK(cudaMallocHost(&tier.h_stage, (size_t)Tier::NSTAGE * tier.slot_bytes));
            for (int i = 0; i < Tier::NSTAGE; ++i) CK(cudaEventCreateWithFlags(&tier.stage_ev[i], cudaEventDisableTiming));
        }
        const int si = tier.stage_cur;
        tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
        if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));
        uint8_t* hb = tier.h_stage + (size_t)si * tier.slot_bytes;
        if (!pack.pread_all(hb, x.off, x.bytes)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)slot], hb, x.bytes, cudaMemcpyHostToDevice, cs));
        CK(cudaEventRecord(tier.stage_ev[si], cs));
        tier.stage_used[si] = true;
        tier.fetch_bytes += x.bytes;
        return;
    }
    CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)slot], src, x.bytes, cudaMemcpyHostToDevice, cs));
    tier.fetch_bytes += x.bytes;
}

// least recently used slot that is not protected (hot region only unless allow_scratch)
int Engine::pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need) {
    const int lo = hot_region ? 0 : tier.nhot;
    const int hi = hot_region ? tier.nhot : tier.nslots;
    // slots are exact-size: take the LRU slot of the same size class first, else the LRU of any slot that is large enough
    int best = -1, best_any = -1;
    uint64_t bl = ~0ull, bl_any = ~0ull;
    for (int s = lo; s < hi; ++s) {
        if (protect[(size_t)s]) continue;
        const uint32_t cap = tier.slot_cap[(size_t)s];
        if (cap < need) continue;
        const uint64_t lu = tier.last[(size_t)s];
        if (cap == need) { if (lu < bl) { bl = lu; best = s; } }
        else if (lu < bl_any) { bl_any = lu; best_any = s; }
    }
    return best >= 0 ? best : best_any;
}

// MoE routed branch in POOL mode: needs the router ids on the host
void Engine::pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T) {
    // sp-moe: a decode step (T <= 8) stages the table and the pair list in PINNED ring buffers: cudaMemcpyAsync from pageable memory is staged by the driver and
    // blocks the host for ~10-20 us each (2 per layer, 28 layers), while the GPU idles behind it. The ring is safe because the host waits for the router ids of every layer
    // (all earlier copies have run by then) and a layer makes at most 3 calls. Prefill groups keep the pageable path (several groups per layer, no wait between them).
    const bool ring = (T <= 8) && h_tab_ring != nullptr;
    std::vector<ncx::ExpDesc> tab_v;
    std::vector<int> pairs_v;
    ncx::ExpDesc* tab = nullptr;
    int* pairs = nullptr;
    int npairs = 0;
    if (ring) {
        ring_i = (ring_i + 1) & 15;
        tab = h_tab_ring + (size_t)ring_i * NEXP;
        pairs = h_pairs_ring + (size_t)ring_i * 128;
    } else {
        tab_v.assign((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        pairs_v.reserve((size_t)T * TOPK);
        tab = tab_v.data();
    }
    if (ring) for (int e = 0; e < NEXP; ++e) tab[e] = ncx::ExpDesc{nullptr, 0, 0, 0, 0};
    for (int e : experts) {
        const int g = base_g + e;
        ncx::ExpDesc d = h_tab_meta[(size_t)g];
        d.base = tier.d_pool + tier.slot_off[(size_t)tier.res[(size_t)g]];
        tab[(size_t)e] = d;
        for (int p : by_e[(size_t)e]) { if (ring) pairs[npairs++] = p; else pairs_v.push_back(p); }
    }
    if (!ring) { pairs = pairs_v.data(); npairs = (int)pairs_v.size(); }
    CK(cudaMemcpyAsync(d_tab, tab, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pairs, pairs, (size_t)npairs * 4, cudaMemcpyHostToDevice, st));
    ncx::set_expert_rows(T);
    ncx::launch_expert_pairs(d_tab, d_topk_ids, d_pairs, npairs, TOPK, CLAMP, d_e8p, xs, st);
}

void Engine::run_moe_pool(Layer& l, int T, int phase) {
    if (phase == 2) {  // finish of a decode step whose copies were issued by phase 3: wait for them, run the experts, collect the CPU experts, combine
        if (!pp.grp.empty()) CK(cudaStreamWaitEvent(st, ev_copy, 0));
        if (!pp.res_list.empty() || !pp.grp.empty()) {
            std::vector<int> all(pp.res_list);
            all.insert(all.end(), pp.grp.begin(), pp.grp.end());
            pool_group(all, pp.by_e, pp.base_g, T);
            pp.res_list.clear();
        }
        for (int ss : pp.tmp_scratch) {  // scratch-served misses are not kept
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
        }
        pp.tmp_scratch.clear();
        if (!pp.cjobs.empty()) {
            cpool->wait();
            if (cpu_mapped && T <= 6) {  // sp-moe: the CPU experts wrote into mapped pinned memory; the scatter kernel reads it in place (no H2D behind a promotion on the copy engine)
                std::memcpy(h_cpidx_m, pp.cpair.data(), pp.cpair.size() * 4);
                ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)pp.cjobs.size(), xs.y, st);
            } else {
                CK(cudaMemcpyAsync(d_ycpu, h_ycpu.data(), pp.cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
                copy_cpidx(pp.cpair);
                ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)pp.cjobs.size(), xs.y, st);
            }
        }
        ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
        pp.active = false;
        return;
    }
    const int P = T * TOPK;
    const bool decode_like = (T <= 8);
    const bool use_cpu = cpool && decode_like && cpu_experts_on;  // nc-fastmtp: off while drafting, so an expert is computed by the same kernel in a window and in a plain step
    const double ht_a = prof ? now_s() : 0;
    if (phase != 3 && phase != 5) {
        pp.early = early_on && d_tab_all && decode_like && !peer && !pool_heat && taps_dir.empty() && !sub_cb;
        CK(cudaMemcpyAsync(h_ids, d_topk_ids, (size_t)P * 4, cudaMemcpyDeviceToHost, st));
        if (use_cpu) CK(cudaMemcpyAsync(h_lat.data(), d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, st));
        ncx::launch_expert_prep(d_latent, T, xs, st);
        CK(cudaEventRecord(ev_ids, st));  // the host waits for the ids on this event, not for the whole stream: the early expert launch below is queued behind it
        if (pp.early) {  // the experts that are in the pool right now run straight away, from the device-side table; the pairs of absent experts are skipped by the kernels
            ncx::set_expert_rows(T);
            ncx::launch_expert_pairs(d_tab_all + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, P, TOPK, CLAMP, d_e8p, xs, st);
        }
        if (phase == 1) return;  // request only: the host waits for the ids in phase 3, after the mixer and the shared expert are queued
        if (phase == 4) {  // speculative first half (ov path): the combine is queued as if no expert missed; the host checks the ids in phase 5 and only a layer with a miss repeats it
            ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
            return;
        }
        if (pp.early) CK(cudaEventSynchronize(ev_ids));
        else CK(cudaStreamSynchronize(st));
    } else {
        CK(cudaEventSynchronize(ev_ids));
    }
    const double ht_b = prof ? now_s() : 0;
    const int base_g = l.moe_slot * NEXP;
    // pairs per expert
    std::vector<std::vector<int>>& by_e = pp.by_e;  // persistent: only the experts touched by the previous layer are cleared
    if (by_e.empty()) by_e.resize(NEXP);
    for (int e : pp.touched) by_e[(size_t)e].clear();
    pp.touched.clear();
    for (int p = 0; p < P; ++p) { auto& v = by_e[(size_t)h_ids[p]]; if (v.empty()) pp.touched.push_back(h_ids[p]); v.push_back(p); }
    if (T > 1 && T <= 8) { w_pairs += P; w_uniq += (long)pp.touched.size(); }
    std::vector<int> resident, missing, cpu_list;
    for (int e = 0; e < NEXP; ++e) {
        if (by_e[(size_t)e].empty()) continue;
        if (tier.res[(size_t)(base_g + e)] >= 0) { resident.push_back(e); continue; }
        // a miss: computed in place on the CPU from the RAM slab; an expert that keeps missing is promoted into VRAM
