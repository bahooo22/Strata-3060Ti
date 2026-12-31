// ncx: ncx_main_layers.cuh - part 08 of the ncx_main split. Engine::reset, run_gdp, run_dsa
        for (int ss : pp.tmp_scratch) {  // scratch-served misses are not kept
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
        }
        pp.tmp_scratch.clear();
        if (!pp.cjobs.empty()) {
            cpool->wait();
            if (cpu_mapped && T <= 8) {  // sp-moe: the CPU experts wrote into mapped pinned memory; the scatter kernel reads it in place (no H2D behind a promotion on the copy engine)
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
    const bool use_cpu = cpool && decode_like && cpu_experts_on && (cpu_max_pinned > 0 || cpu_max_pageable > 0);  // nc-fastmtp: off while drafting
    const double ht_a = prof ? now_s() : 0;
    if (phase != 3 && phase != 5) {
        if ((size_t)l.moe_slot < promo_pending.size() && promo_pending[(size_t)l.moe_slot]) {
            CK(cudaStreamWaitEvent(st, ev_promo[(size_t)l.moe_slot], 0));
            promo_pending[(size_t)l.moe_slot] = 0;
        }
        if (decode_like) {
            tab_flush(l.moe_slot);
        }
        pp.early = early_on && d_tab_all && decode_like && !peer && taps_dir.empty() && !sub_cb;
        CK(cudaMemcpyAsync(h_ids, d_topk_ids, (size_t)P * 4, cudaMemcpyDeviceToHost, st));
        if (use_cpu) CK(cudaMemcpyAsync(h_lat.data(), d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, st));
        ncx::launch_expert_prep(d_latent, T, xs, st);
        CK(cudaEventRecord(ev_ids, st));  // the host waits for the ids on this event, not for the whole stream: the early expert launch below is queued behind it
#if defined(STRATA_USE_HIP)
        static const int hip_kick_env = std::getenv("NCX_HIP_KICK") ? std::atoi(std::getenv("NCX_HIP_KICK")) : -1;
        const bool hip_kick = (hip_kick_env >= 0) ? (hip_kick_env != 0) : (arch.cls == ncx::ArchClass::RDNA4);
        if (hip_kick && phase == 1) (void)cudaStreamQuery(st);
#endif
        if (pp.early) {  // the experts that are in the pool right now run straight away, from the device-side table; the pairs of absent experts are skipped by the kernels
#if defined(STRATA_USE_HIP)
            if (pack.iq_experts()) {
                const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(l.moe_slot));
            }
#endif
            ncx::set_expert_rows(T);
            ncx::launch_expert_pairs(d_tab_all + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, P, TOPK, CLAMP, d_e8p, xs, st);
        }
        if (phase == 1) return;  // request only: the host waits for the ids in phase 3, after the mixer and the shared expert are queued
        if (phase == 4) {  // speculative first half (ov path): the combine is queued as if no expert missed; the host checks the ids in phase 5 and only a layer with a miss repeats it
            ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
            return;
        }
        CK(cudaEventSynchronize(ev_ids));
    } else {
        CK(cudaEventSynchronize(ev_ids));
    }
    const double ht_b = prof ? now_s() : 0;
    const int base_g = l.moe_slot * NEXP;
    // P16 fast path: on phase 5 (spec_tail), if every routed expert is already resident in VRAM and pp.early already ran them,
    // return immediately without scanning/rebuilding by_e or touching missing/cpu_list!
    if (phase == 5 && pp.early && !peer) {
        bool any_miss = false;
        for (int p = 0; p < P; ++p) {
            if (tier.res[(size_t)(base_g + h_ids[p])] < 0) { any_miss = true; break; }
        }
        if (!any_miss) {
            if (decode_like && (pool_heat || async_promo)) {
                if (l.moe_slot == 0) {
                    heat_rows += T;
                    if (heat_rows >= 64) { for (float& h : tier.heat) h *= 0.75f; heat_rows = 0; }
                }
                for (int p = 0; p < P; ++p) {
                    const int g = base_g + h_ids[p];
                    tier.heat[(size_t)g] += 1.0f;
                    const int rs = tier.res[(size_t)g];
                    tier.last[(size_t)rs] = tier.clock++;
                    vlru.touch(rs, g);
                    ++tier.hits;
                }
            } else {
                tier.hits += (size_t)P;
            }
            pp.redo = false;
            return;
        }
    }
    // pairs per expert
    std::vector<std::vector<int>>& by_e = pp.by_e;  // persistent: only the experts touched by the previous layer are cleared
    if (by_e.empty()) by_e.resize(NEXP);
    for (int e : pp.touched) by_e[(size_t)e].clear();
    pp.touched.clear();
    for (int p = 0; p < P; ++p) {
        const int e = h_ids[p];
        if (peer && peer_own1[(size_t)(base_g + e)]) continue;
        auto& v = by_e[(size_t)e];
        if (v.empty()) pp.touched.push_back(e);
        v.push_back(p);
    }
    if (T > 1 && T <= 8) { w_pairs += P; w_uniq += (long)pp.touched.size(); }
    if (decode_like && (pool_heat || async_promo)) {
        if (l.moe_slot == 0) {
            heat_rows += T;
            if (heat_rows >= 64) { for (float& h : tier.heat) h *= 0.75f; heat_rows = 0; }
        }
        for (int e : pp.touched) tier.heat[(size_t)(base_g + e)] += 1.0f;
    }
    std::vector<int> resident, missing, cpu_list;
    // MXFP4 blocks of a .gguf are converted when they are read: an expert that is only in the file goes to the card, not to the CPU
    auto cpu_can_read = [&](int g) { return !(pack.mx_blocks && source_home(g) == HOME_PACK); };
    if (use_cpu && async_promo) {
        std::vector<int> non_pinned, pinned_miss;
        for (int e = 0; e < NEXP; ++e) {
            if (by_e[(size_t)e].empty()) continue;
            const int g = base_g + e;
            if (tier.res[(size_t)g] >= 0) { resident.push_back(e); continue; }
            if (source_home(g) == HOME_PINNED) pinned_miss.push_back(e);
            else if (!cpu_can_read(g)) missing.push_back(e);
            else non_pinned.push_back(e);
        }
        // Coldest misses compute in place on CPU (zero PCIe stall); overflow hottest misses (if any) go to GPU copy+compute.
        std::sort(pinned_miss.begin(), pinned_miss.end(), [&](int a, int b) {
            return tier.heat[(size_t)(base_g + a)] < tier.heat[(size_t)(base_g + b)];
        });
        for (int e : non_pinned) {
            if ((int)cpu_list.size() < cpu_max_pageable) { cpu_list.push_back(e); ++tier.miss_heat[(size_t)(base_g + e)]; }
            else missing.push_back(e);
        }
        int pin_cpu = 0;
        for (int e : pinned_miss) {
            if (pin_cpu < cpu_max_pinned) { cpu_list.push_back(e); ++tier.miss_heat[(size_t)(base_g + e)]; ++pin_cpu; }
            else missing.push_back(e);
        }
    } else {
        for (int e = 0; e < NEXP; ++e) {
            if (by_e[(size_t)e].empty()) continue;
            if (tier.res[(size_t)(base_g + e)] >= 0) { resident.push_back(e); continue; }
            // a miss: computed in place on the CPU from the RAM slab; an expert that keeps missing is promoted into VRAM
            if (use_cpu && cpu_can_read(base_g + e) && ++tier.miss_heat[(size_t)(base_g + e)] < cpu_admit) cpu_list.push_back(e);
            else { missing.push_back(e); if (use_cpu) tier.miss_heat[(size_t)(base_g + e)] = 0; }
        }
    }
    auto run_group = [&](const std::vector<int>& experts) { pool_group(experts, by_e, base_g, T); };
    // sp-pp-pool: a prefill chunk issues the copies of its first two groups of missing experts BEFORE anything else is launched (they run on the copy engine while the mixer / the resident experts compute)
    const bool pf_pipe = !decode_like && pool_overlap && tier.nscratch >= 2 && !missing.empty();
    const int pf_half = pf_pipe ? tier.nscratch / 2 : 0, pf_sbase = tier.nslots - tier.nscratch;
    size_t pf_next = 0;
    int pf_gi = 0;
    std::vector<int> pf_grp[2];
    auto pf_issue = [&]() {  // copy group pf_gi (half pf_gi & 1 of the scratch region) on the copy stream
        const int h = pf_gi & 1;
        if (pf_next >= missing.size()) { pf_grp[h].clear(); ++pf_gi; return; }
        if (pf_gi >= 2) CK(cudaStreamWaitEvent(stc, ev_comp[h], 0));  // the compute of group pf_gi-2 has finished reading this half
        pf_grp[h].clear();
        static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;  // timing probe only (wrong tokens): the prefill expert uploads are skipped = the compute-only bound
        if (pp_readahead && !nocopy) {
            const int count = (int)std::min<size_t>((size_t)pf_half, missing.size() - pf_next);
            const int slot0 = pf_sbase + h * pf_half;
            fetch_prefill_readahead(missing.data() + pf_next, count, base_g, slot0);
            for (int n = 0; n < count; ++n) {
                const int e = missing[pf_next++];
                const int g = base_g + e;
                const int s = slot0 + n;
                pp_note_stg_slot(s);
                tier.res[(size_t)g] = s;
                tier.slot_g[(size_t)s] = g;
                ++tier.misses;
                ++tier.scratch_fetch;
                pf_grp[h].push_back(e);
            }
        } else
        for (int n = 0; pf_next < missing.size() && n < pf_half; ++n) {
            const int e = missing[pf_next++];
            const int g = base_g + e;
            const int s = pf_sbase + h * pf_half + n;
            if (!nocopy) fetch_expert(g, s, stc);
            if (pp_on && s + 1 > pp_stg_used_hi) pp_stg_used_hi = s + 1;
            tier.res[(size_t)g] = s;
            tier.slot_g[(size_t)s] = g;
            ++tier.misses;
            ++tier.scratch_fetch;
            pf_grp[h].push_back(e);
        }
        CK(cudaEventRecord(ev_cp[h], stc));
        ++pf_gi;
    };
#if !defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }
#endif
    // resident experts first: no copies
    if (!resident.empty()) {
        for (int e : resident) {
            const int g = base_g + e;
            const int rs = tier.res[(size_t)g];
            tier.last[(size_t)rs] = tier.clock++;
            vlru.touch(rs, g);
            ++tier.hits;
        }
        if (pp.early) {}  // already running (early launch)
        else if (phase == 3 && pool_fuse && decode_like) pp.res_list = resident;  // launched together with the promoted misses in phase 2 (one launch pair, no idle wait for the copies)
        else run_group(resident);
    }
#if defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }  // sp-hip: AMD launches the resident group first, then queues the first two copy groups (the E12 order, copies before the resident launch, cost the 7900 XT 21% of its 4K prefill)
#endif
    // CPU experts: start them now so they run while the GPU works on the resident group and the promoted misses
    std::vector<ncx::NcxCpuExpertJob>& cjobs = pp.cjobs;
    std::vector<int>& cpair = pp.cpair;
    cjobs.clear();
    cpair.clear();
    if (!cpu_list.empty()) {
        for (int i = 0; i < T * LAT; ++i) h_zf[(size_t)i] = bf2f_host(h_lat[(size_t)i]);
        for (int e : cpu_list) {
            const int g = base_g + e;
            const ncx::Expert& x = pack.experts[(size_t)g];
            const TierHome home = source_home(g);
            const uint8_t* slab = home == HOME_PINNED ? tier.pin_host_ptr(g)
                                  : home == HOME_PAGEABLE ? tier.h_pageable.get() + tier.pageable_off[(size_t)g]
                                                          : pack.at(x.off);
            if (home == HOME_PACK) {
                ++tier.ssd_reads;
                if (pack.is_gguf) {
                    // P13: GGUF stores w1 and w2 in separate tensors; prefetch both exact file ranges.
                    ncx_prefetch_mmap(pack.map + x.off, x.w1_raw_bytes);
                    ncx_prefetch_mmap(pack.map + x.w2_file_off, x.w2_raw_bytes);
                } else {
                    ncx_prefetch_mmap(slab, x.bytes);
                }
            }
            for (int p : by_e[(size_t)e]) {
                ncx::NcxCpuExpertJob j;
                j.slab = slab;
                j.w2_ptr = (home == HOME_PACK && pack.is_gguf) ? pack.at(x.w2_file_off) : nullptr;
                j.w2off = h_tab_meta[(size_t)g].w2off;
                j.c1 = h_tab_meta[(size_t)g].c1;
                j.c2 = h_tab_meta[(size_t)g].c2;
                j.flags = h_tab_meta[(size_t)g].flags;
                j.z = h_zf.data() + (size_t)(p / TOPK) * LAT;
                j.zh = nullptr;
                j.y = ((cpu_mapped && T <= 8) ? h_ycpu_m : h_ycpu.data()) + cjobs.size() * LAT;
                cjobs.push_back(j);
                cpair.push_back(p);
            }
            ++tier.cpu_expert_calls;
            ++tier.misses;
        }
        cpool->submit(cjobs.data(), (int)cjobs.size());
    }
    if (phase == 3 && decode_like) {
        kcopy = kcopy_opt && !cpool;
        const cudaStream_t sf = kcopy ? st : stc;
        // decode with copy overlap: missed experts on GPU are admitted into the hot region (or scratch if cold) and copied on stc (or st with NCX_KCOPY=1)
        // while CPU-computed misses run in parallel and hot CPU misses promote asynchronously in the background on stc.
        std::vector<char> protect((size_t)tier.nslots, 0);
        for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        if (sm120_overlap_on) {
            for (int ps = 0; ps < tier.nhot_active; ++ps) {
                const int pg = tier.slot_g[(size_t)ps];
                if (pg >= 0 && ncx::sm120::overlap_supports_layer(pg / NEXP)) protect[(size_t)ps] = 1;
            }
        }
        pp.grp.clear();
        pp.tmp_scratch.clear();
        for (size_t mi = 0; mi < missing.size(); ) {
            const int e = missing[mi];
            const int g = base_g + e;
            const uint32_t bytes_g = pack.experts[(size_t)g].bytes;
            const int s = pool_heat ? pick_victim_heat(protect, bytes_g) : pick_victim(protect, true, bytes_g);
            if (s < 0) {
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (ss < tier.nslots) {
                    fetch_expert(g, ss, sf);
                    tier.res[(size_t)g] = ss;
                    tier.slot_g[(size_t)ss] = g;
                    pp.tmp_scratch.push_back(ss);
                    ++tier.misses;
                    pp.grp.push_back(e);
                    ++mi;
                    continue;
                }
                if (!pp.grp.empty()) {
                    // Flush current overlap batch into compute stream and recycle tmp_scratch instead of deadlocking (#11440)
                    if (!kcopy) {
                        CK(cudaEventRecord(ev_copy, sf));
                        CK(cudaStreamWaitEvent(st, ev_copy, 0));
                    }
                    run_group(pp.grp);
                    CK(cudaStreamSynchronize(st));
                    for (int ts : pp.tmp_scratch) {
                        const int tg = tier.slot_g[(size_t)ts];
                        if (tg >= 0) tier.res[(size_t)tg] = -1;
                        tier.slot_g[(size_t)ts] = -1;
                    }
                    pp.tmp_scratch.clear();
                    pp.grp.clear();
                    continue;  // retry missing[mi] with fresh scratch slots
                }
                std::fprintf(stderr, "expert pool deadlock (overlap)\n");
                std::exit(7);
            }
            if (pool_heat) {
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (gv >= 0 && ss < tier.nslots) {
                    const double dg = (double)tier.heat[(size_t)g] / (double)std::max<uint32_t>(1u, bytes_g);
                    const double dv = (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
                    if (dg <= dv * (double)admit_margin) {
                        fetch_expert(g, ss, sf);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        pp.tmp_scratch.push_back(ss);
                        ++tier.misses;
                        pp.grp.push_back(e);
                        ++mi;
                        continue;
                    }
                }
            }
            protect[(size_t)s] = 1;
            const int gv = tier.slot_g[(size_t)s];
            if (gv >= 0) {
                tier.res[(size_t)gv] = -1;
                tab_dirty[(size_t)(gv / NEXP)] = 1;
            }
            fetch_expert(g, s, sf);
            tier.res[(size_t)g] = s;
            tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            vlru.touch(s, g);
            ++tier.misses;
            pp.grp.push_back(e);
            ++mi;
        }
        if (!pp.grp.empty() && !kcopy) CK(cudaEventRecord(ev_copy, sf));
        kcopy = false;
        // Enqueue async background promotions for hot CPU-computed misses AFTER ev_copy so they never stall phase 2!
        if (async_promo && !cpu_list.empty()) enqueue_async_promos(l, cpu_list, protect);
        pp.base_g = base_g;
        pp.active = true;
        if (prof) { ht_sync += ht_b - ht_a; ht_host += now_s() - ht_b; ++ht_n; }
        return;
    }
    if (pf_pipe) {
        // prefill batch: the scratch region is two halves; the copy of group i+2 (copy stream) overlaps the expert compute of groups i / i+1
        int gdone = 0;
        while (gdone < pf_gi) {
            const int h = gdone & 1;
            if (!pf_grp[h].empty()) {
                CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
                run_group(pf_grp[h]);
                CK(cudaEventRecord(ev_comp[h], st));
                if (pp_on) pp_super_had_prev = true;  // P15: ensure any subsequent prefill_super waits for ev_comp[h] before reusing staging slots
                for (int e : pf_grp[h]) {  // scratch slots are not kept (the kernel already holds its table)
                    const int g = base_g + e;
                    const int s = tier.res[(size_t)g];
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)s] = -1;
                    tier.last[(size_t)s] = 0;
                }
            }
            ++gdone;
            if (pf_next < missing.size()) pf_issue();  // refills the half that group gdone-1 just released (the copy waits for its compute event)
        }
        missing.clear();
    }
    // missing experts: decode steps admit hot misses into VRAM (or scratch if cold), prefill batches use the scratch region
    std::vector<char> bg_protect((size_t)tier.nslots, 0);
    if (decode_like) for (int e : resident) bg_protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
    size_t i = 0;
    while (i < missing.size()) {
        std::vector<int> grp;
        std::vector<int> tmp_sc;
        std::vector<char> protect((size_t)tier.nslots, 0);
        const bool hot = decode_like && tier.nhot_active > 0;
        // sp-moe: with the early launch the resident experts already run on `st`; the miss copies go to the copy stream NOW (the copy engine at full rate beside the resident kernels and the
        // mixer) and the miss kernels wait for them by event. The slots of this layer's resident experts are protected (their kernels read them concurrently).
        const bool cc = hot && pp.early && miss_stc;
        if (cc) for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        if (hot && sm120_overlap_on) {
            for (int ps = 0; ps < tier.nhot_active; ++ps) {
                const int pg = tier.slot_g[(size_t)ps];
                if (pg >= 0 && ncx::sm120::overlap_supports_layer(pg / NEXP)) protect[(size_t)ps] = 1;
            }
        }
        const int cap = hot ? tier.nhot_active : tier.nscratch;
        while (i < missing.size() && (int)grp.size() < cap) {
            const int e = missing[i++];
            const int g = base_g + e;
            const uint32_t bytes_g = pack.experts[(size_t)g].bytes;
            int s = (hot && pool_heat) ? pick_victim_heat(protect, bytes_g) : pick_victim(protect, hot, bytes_g);
            if (s < 0) {
                if (hot) {
                    const int ss = tier.nhot + (int)tmp_sc.size();
                    if (ss < tier.nslots) {
                        fetch_expert(g, ss, cc ? stc : st);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        tmp_sc.push_back(ss);
                        ++tier.misses;
                        grp.push_back(e);
                        continue;
                    }
                }
                --i;
                break;
            }
            if (hot && pool_heat) {
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)tmp_sc.size();
                if (gv >= 0 && ss < tier.nslots) {
                    const double dg = (double)tier.heat[(size_t)g] / (double)std::max<uint32_t>(1u, bytes_g);
                    const double dv = (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
                    if (dg <= dv * (double)admit_margin) {
                        fetch_expert(g, ss, cc ? stc : st);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        tmp_sc.push_back(ss);
                        ++tier.misses;
                        grp.push_back(e);
                        continue;
                    }
                }
            }
            protect[(size_t)s] = 1;
            bg_protect[(size_t)s] = 1;
            const int gv = tier.slot_g[(size_t)s];
            if (gv >= 0) {
                tier.res[(size_t)gv] = -1;
                if (hot) tab_dirty[(size_t)(gv / NEXP)] = 1;
            }
            fetch_expert(g, s, cc ? stc : st);
            if (pp_on && !hot && s + 1 > pp_stg_used_hi) pp_stg_used_hi = s + 1;
            tier.res[(size_t)g] = s;
            if (hot) tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            if (hot) vlru.touch(s, g);
            ++tier.misses;
            if (!hot) ++tier.scratch_fetch;
            grp.push_back(e);
        }
        if (grp.empty()) { std::fprintf(stderr, "expert pool deadlock\n"); std::exit(7); }
        if (cc) {
            CK(cudaEventRecord(ev_copy, stc));
            CK(cudaStreamWaitEvent(st, ev_copy, 0));
        }
        run_group(grp);
        for (int ss : tmp_sc) {
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
        }
        if (!hot) {  // scratch slots are not kept: forget them so the next batch may reuse them
            for (int e : grp) {
                const int g = base_g + e;
                const int s = tier.res[(size_t)g];
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)s] = -1;
                tier.last[(size_t)s] = 0;
            }
        }
    }
    if (decode_like && async_promo && !cpu_list.empty()) enqueue_async_promos(l, cpu_list, bg_protect);
    if (!cjobs.empty()) {
        cpool->wait();
        if (cpu_mapped && T <= 8) {
            std::memcpy(h_cpidx_m, cpair.data(), cpair.size() * 4);
            ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)cjobs.size(), xs.y, st);
        } else {
            CK(cudaMemcpyAsync(d_ycpu, h_ycpu.data(), cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
            copy_cpidx(cpair);
            ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)cjobs.size(), xs.y, st);
        }
    }
    if (phase == 5) {
        pp.redo = !cjobs.empty() || !missing.empty();
        if (!pp.redo) return;  // nothing missed: the combine queued in phase 4 is the result
    }
    // Peer mode uses phase 0 only. forward() joins both sets of rows after the shared expert.
    if (!peer) ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
}

void Engine::reset() {
    if (pp_on) pp_end();
    pos = 0;
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    if (!tier.heat.empty()) {
        for (size_t i = 0; i < tier.heat.size(); ++i)
            tier.heat[i] = std::min(2.0f, std::max(0.05f, pack.experts[i].p_hit * 25.0f));
        heat_rows = 0;
    }
    for (auto& l : L) {
        if (l.mixer == 1) {
            CK(cudaMemsetAsync(l.gdp.q_conv, 0, (size_t)DQ * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.k_conv, 0, (size_t)DK * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.v_conv, 0, (size_t)DV * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.ssm, 0, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, st));
        } else if (l.mixer == 2 && kv_stream_on && l.dsa.kv_stream.h_kc) {
            l.dsa.kv_stream.reset_hot_cache(st);
        }
    }
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (kv_stream_on) {
        release_tmp_kv_mirror();
        size_t freed_host = 0, pinned_now = 0;
        for (auto& l : L) {
            if (l.mixer != 2 || !l.dsa.kv_stream.h_kc) continue;
            freed_host += l.dsa.kv_stream.reset_host_tail();
            pinned_now += l.dsa.kv_stream.pinned_host_bytes();
        }
        kv_stream_host_bytes = pinned_now;
        if (freed_host > 0) {
            std::fprintf(stderr, "[kv] reset: unpinned %.2f MiB lazy host KV tail (pinned now %.2f MiB)\n",
                         freed_host / 1048576.0, pinned_now / 1048576.0);
        }
    }
    kv_trim();
    if (kv_elastic) {  // the context is empty again: give the KV memory back and restore any trimmed hot-pool chunks
        const size_t before = kv_arena.mapped_bytes();
        const size_t ret_before = kv_arena.returned_chunks();
        if (pool_elastic && tier.nhot_active < tier.nhot && pool_arena.chunk_size() == pool_arena.granule()) {
            kv_arena.shrink_with(0, [&](auto h) { return pool_arena.give_chunk(h); });
        } else {
            kv_arena.shrink(0);
        }
#if defined(STRATA_USE_HIP)
        if (before > 0 && kv_arena.rotate_vas()) {
            const bool use_planar = sm120_kv_planar && (kv_type == NcKvType::Q8_0 || kv_type == NcKvType::FP8);
            size_t ridx = 0;
            for (auto& ly : L) {
                if (ly.mixer != 2) continue;
                Dsa& d = ly.dsa;
                d.kc = kv_arena.region_va(ridx++);
                d.vc = kv_arena.region_va(ridx++);
                if (use_planar) {
                    d.ks = kv_arena.region_va(ridx++);
                    d.vs = kv_arena.region_va(ridx++);
                }
                d.ikc = (bf16*)kv_arena.region_va(ridx++);
                if (sm120_idx_on) d.ikc_f16 = kv_arena.region_va(ridx++);
            }
            // Invalidate any captured hipGraphs that may have baked old KV pointers.
            for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
            seg_graphs.clear();
        }
#endif
        const size_t ret_now = kv_arena.returned_chunks() - ret_before;
        kv_logged = 0;
        restore_hot_pool_after_kv();
        if (sm120_overlap_on) refresh_sm120_overlap_tables();
        if (before > 0) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] reset: unmapped %.3f GiB (mapped now %.3f GiB, returned %zu chunks to pool); device used %.2f GiB\n",
                         before / 1073741824.0, kv_arena.mapped_bytes() / 1073741824.0, ret_now, (tb - fb) / 1073741824.0);
        }
    }
}

void Engine::run_gdp(Layer& l, int T, bool skip_wo, bool x_prequant, bool* wo_preq_out) {
    Gdp& g = l.gdp;
    const auto state = g.state(prefill_slot);
    const int dq_l = gdp_dq(), dk_l = gdp_dk(), dv_l = gdp_dv(), dg_l = gdp_dg();
    const int dd_l = gdp_dd(), db_l = gdp_db(), gf_l = gdp_fused(), gh_l = gdp_heads();
    pmark("g_pre");
    auto run_in = [&](bf16* dst) {
        if (g.split_in) {
            static const bool gdp6_on = (!std::getenv("NCX_HIP_GDP6") || std::atoi(std::getenv("NCX_HIP_GDP6")) != 0) &&
                                        (!std::getenv("NCX_HIP_IQ") || std::atoi(std::getenv("NCX_HIP_IQ")) != 0);
            if (gdp6_on && !(sm120_v3_trunk_on && T <= 8) && !(sm120_iq_single_on && (T == 1 || T == 4 || T == 8)) &&
                (T <= 8 || (record_hist && T <= HIST_SLOTS)) &&
                g.w_in_parts[0].is_iq() && g.w_in_parts[1].is_iq() && g.w_in_parts[2].is_iq() &&
                g.w_in_parts[3].is_iq() && g.w_in_parts[4].bf && g.w_in_parts[5].bf) {
                const int codes[4] = {g.w_in_parts[0].code, g.w_in_parts[1].code, g.w_in_parts[2].code, g.w_in_parts[3].code};
                const uint8_t* raws[4] = {g.w_in_parts[0].raw, g.w_in_parts[1].raw, g.w_in_parts[2].raw, g.w_in_parts[3].raw};
                const int ns[4] = {dq_l, dk_l, dv_l, dg_l};
#if defined(STRATA_USE_HIP)
                const int step_g6 = 8;
#else
                const int step_g6 = 16;
#endif
                for (int r0 = 0; r0 < T; r0 += step_g6) {
                    const int mm = std::min(step_g6, T - r0);
                    ncx::launch_gdp_in_iq6(codes, raws, ns, g.w_in_parts[4].bf, dd_l, g.w_in_parts[5].bf, db_l,
                                           d_normed + (size_t)r0 * H, mm, H, dst + (size_t)r0 * gf_l, st,
                                           x_prequant && r0 == 0 && mm == T);
                }
            } else
            if (T == 1) {
                qlin(g.w_in_parts[0], d_normed, 1, dst);
                qlin(g.w_in_parts[1], d_normed, 1, dst + dq_l);
                qlin(g.w_in_parts[2], d_normed, 1, dst + dq_l + dk_l);
                qlin(g.w_in_parts[3], d_normed, 1, dst + dq_l + dk_l + dv_l);
                qlin(g.w_in_parts[4], d_normed, 1, dst + dq_l + dk_l + dv_l + dg_l);
                qlin(g.w_in_parts[5], d_normed, 1, dst + dq_l + dk_l + dv_l + dg_l + dd_l);
            } else if (!tp_on() && gdp_in_f16(g, dst, T)) {
            } else {
                qlin(g.w_in_parts[0], d_normed, T, d_gdp_q);
                qlin(g.w_in_parts[1], d_normed, T, d_gdp_k);
                qlin(g.w_in_parts[2], d_normed, T, d_gdp_v);
                qlin(g.w_in_parts[3], d_normed, T, d_gdp_gate);
                qlin(g.w_in_parts[4], d_normed, T, d_gdp_decay);
                qlin(g.w_in_parts[5], d_normed, T, d_gdp_beta);
                ncx::launch_pack_6_bf16(d_gdp_q, dq_l, d_gdp_k, dk_l, d_gdp_v, dv_l, d_gdp_gate, dg_l, d_gdp_decay, dd_l, d_gdp_beta, db_l, dst, T, st);
            }
        } else {
            qlin(g.w_in, d_normed, T, dst, x_prequant);
        }
    };
    const bool rec_commit = record_hist && T <= HIST_SLOTS && g.ver_fused != nullptr && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3;
    if (rec_commit) {
        run_in(g.ver_fused);
        pmark("g_in");
        int8_t* gxq = nullptr; float* gxsc = nullptr;
        bool gpq = false;
#if defined(STRATA_USE_HIP)
        if (wo_preq_out != nullptr && T <= 8 && g.wo.is_iq() && g.wo.K <= 3072) { ncx::hip_act_buf_ptrs(&gxq, &gxsc); gpq = (gxq && gxsc); }
#endif
        ncx::GdpCommitDesc desc{g.ver_fused, state.q_conv, state.k_conv, state.v_conv, g.conv_w, g.A_log, g.dt_bias, state.ssm};
        ncx::launch_gdp_verify_ro(desc, g.o_norm, d_gdp_o, d_gdp_onorm, T, gh_l, -1e30f, EPS, st, gxq, gxsc);
        pmark("g_ver_ro");
        if (wo_preq_out) *wo_preq_out = gpq;
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer, gpq);
        return;
    }
    run_in(d_gdp_fused);
    pmark("g_in");
#if !defined(STRATA_USE_HIP)
    if (batch_decode) {
        if (T < 1 || T > NCX_MAX_SLOTS) std::abort();
        NcGdpRows rows{T, GDP_FUSED};
        static_assert(NCX_MAX_SLOTS <= sizeof(rows.slot) / sizeof(rows.slot[0]));
        std::copy_n(row_slot, T, rows.slot);
        const bf16* q = d_gdp_fused;
        const bf16* k = q + DQ;
        const bf16* v = k + DK;
        const bf16* gate = v + DV;
        const bf16* decay = gate + DG;
        nc_gdp_t1_fused(q, g.q_conv, g.conv_w, k, g.k_conv, g.conv_w + DQ * 4,
                        v, g.v_conv, g.conv_w + (DQ + DK) * 4, decay, decay + DD, g.A_log,
                        g.dt_bias, g.ssm, gate, g.o_norm, d_gdp_onorm, GDP_HEADS, -1e30f, EPS, st, rows);
        if (!skip_wo) qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    const bool rec = record_hist && T <= HIST_SLOTS && g.ssm_hist != nullptr;
    // sp-mega: conv + recurrence + o-norm of a decode token/window in one launch (bit-identical; NCX_GDP_FUSE=0 = unfused launches)
    static const bool gdp_fuse = !std::getenv("NCX_GDP_FUSE") || std::atoi(std::getenv("NCX_GDP_FUSE")) != 0;
#if defined(STRATA_USE_HIP)
    if (gdp_fuse && T >= 1 && T <= 8 && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)state.ssm & 15u) == 0u) &&
        (((uintptr_t)d_gdp_fused | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        int8_t* gxq = nullptr; float* gxsc = nullptr;
        bool gpq = false;
        if (wo_preq_out != nullptr && g.wo.is_iq() && g.wo.K <= 3072) { ncx::hip_act_buf_ptrs(&gxq, &gxsc); gpq = (gxq && gxsc); }
        ncx::launch_gdp_fused(d_gdp_fused, T, state.q_conv, g.conv_w, state.k_conv, g.conv_w + (size_t)dq_l * 4, state.v_conv, g.conv_w + (size_t)(dq_l + dk_l) * 4,
                              g.A_log, g.dt_bias, state.ssm, g.o_norm, d_gdp_onorm, gh_l, -1e30f, EPS,
                              rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr, rec ? g.v_hist : nullptr, rec ? g.ssm_hist : nullptr, st, gxq, gxsc);
        pmark("g_fused");
        if (wo_preq_out) *wo_preq_out = gpq;
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer, gpq);
        return;
    }
#endif
    static const bool no_wy = std::getenv("NCX_NO_WY") != nullptr;  // nc-fastmtp: deterministic prefill for the identity tests
    static const bool gdp_fast = !std::getenv("NCX_GDP_FAST") || std::atoi(std::getenv("NCX_GDP_FAST")) != 0;
    if (gdp_fast && T > 1 && !rec && !sub_cb && !no_wy && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3) {
        ncx::launch_gdp_prefill_fused(d_gdp_fused, state.q_conv, state.k_conv, state.v_conv, g.conv_w, g.A_log, g.dt_bias,
                                      state.ssm, g.o_norm, d_gdp_o, d_gdp_onorm, d_gdp_wy, gdp_wy_bytes,
                                      T, gh_l, -1e30f, EPS, st);
        pmark("g_fast_pp");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
    const bf16 *pq = d_gdp_q, *pk = d_gdp_k, *pv = d_gdp_v, *pg = d_gdp_gate, *pd = d_gdp_decay, *pb = d_gdp_beta;
    if (T == 1) {
        pq = d_gdp_fused;
        pk = pq + dq_l;
        pv = pk + dk_l;
        pg = pv + dv_l;
        pd = pg + dg_l;
        pb = pd + dd_l;
    } else {
        if (!d_gdp_q || !d_gdp_k || !d_gdp_v || !d_gdp_gate || !d_gdp_decay || !d_gdp_beta) {
            std::fprintf(stderr, "[ncx] FATAL: GDP split scratch unavailable for T=%d (pp_on=%d)\n", T, pp_on ? 1 : 0);
            std::exit(2);
        }
        nc_split_6_bf16(d_gdp_fused, d_gdp_q, dq_l, d_gdp_k, dk_l, d_gdp_v, dv_l, d_gdp_gate, dg_l, d_gdp_decay, dd_l, d_gdp_beta, db_l, T, st);
    }
#if !defined(STRATA_USE_HIP)
    if (gdp_fuse && T == 1 && !rec && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)state.ssm & 15u) == 0u) &&
        (((uintptr_t)pq | (uintptr_t)pk | (uintptr_t)pv | (uintptr_t)pg | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        nc_gdp_t1_fused(pq, state.q_conv, g.conv_w, pk, state.k_conv, g.conv_w + (size_t)dq_l * 4, pv, state.v_conv, g.conv_w + (size_t)(dq_l + dk_l) * 4, pd, pb, g.A_log,
                        g.dt_bias, state.ssm, pg, g.o_norm, d_gdp_onorm, gh_l, -1e30f, EPS, st);
        pmark("g_fused");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    if (!d_gdp_qc || !d_gdp_kc || !d_gdp_vc) {
        std::fprintf(stderr, "[ncx] FATAL: GDP conv scratch unavailable for T=%d (pp_on=%d)\n", T, pp_on ? 1 : 0);
        std::exit(2);
    }
    nc_gdp_conv1d_silu_qkv(pq, d_gdp_qc, state.q_conv, g.conv_w, dq_l, pk, d_gdp_kc, state.k_conv, g.conv_w + (size_t)dq_l * 4, dk_l, pv, d_gdp_vc,
                           state.v_conv, g.conv_w + (size_t)(dq_l + dk_l) * 4, dv_l, T, st, rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr,
                           rec ? g.v_hist : nullptr);
    pmark("g_conv");
    const bool use_wy = (T >= 32) && !rec && !no_wy && acfg.gdp_wy && d_gdp_wy != nullptr;
    if (!use_wy || !nc_gdp_wy_prefill(cb, d_gdp_wy, gdp_wy_bytes, d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, state.ssm,
                                      d_gdp_o, T, gh_l, -1e30f, st, false, false)) {
        nc_gdp_recurrence(d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, state.ssm, d_gdp_o, T, gh_l, GDP_QK, GDP_V, GDP_HH,
                          -1e30f, st, rec ? g.ssm_hist : nullptr, false, false);
    }
    pmark("g_rec");
    nc_gdp_o_norm_gated(d_gdp_o, pg, g.o_norm, d_gdp_onorm, T, gh_l, GDP_V, EPS, st);
    pmark("g_onorm");
    if (skip_wo) return;
    qlin(g.wo, d_gdp_onorm, T, d_mixer);
}


void Engine::run_dsa(Dsa& d, int p0, int T, bool skip_wo, bool x_prequant) {
    qlin(d.wq, d_normed, T, d_dsa_q, x_prequant);
    DsaCache& dcache = d.cache(prefill_slot);
    const auto drow = [&](int r) -> DsaCache& { return d.cache(batch_decode ? row_slot[r] : prefill_slot); };
    const auto dpos = [&](int t0) { return batch_decode ? row_pos[t0] : dpos(t0); };
    bf16_linear(d_normed, d.wk, d_dsa_k, T, ATT_HD, H);
    bf16_linear(d_normed, d.wv, d_dsa_v, T, ATT_HD, H);
    bf16_linear(d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H);
    for (int r = 0; r < (batch_decode ? T : 1); ++r) {
        const DsaCache& rc = drow(r);
        nc_kv_cache_append(d_dsa_k + (size_t)r * ATT_HD, d_dsa_v + (size_t)r * ATT_HD, rc.kc, rc.vc,
                           dpos(r), batch_decode ? 1 : T, ATT_HD, st, kv_type);
    }
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    for (int r = 0; r < (batch_decode ? T : 1); ++r) {
        nc_idx_k_cache_append(d_idx_kn + (size_t)r * IDX_HD, drow(r).ikc, dpos(r), batch_decode ? 1 : T, IDX_HD, st);
    }
    const int32_t* sparse = nullptr;
    const bool dsa_sparse = batch_decode
        ? std::any_of(row_pos, row_pos + T, [](int p) { return p >= DSA_TOPK; })
        : (p0 + T > DSA_TOPK);
    if (dsa_sparse) {
        bf16_linear(d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        bf16_linear(d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H);
        static const bool topk_fast = !std::getenv("NCX_TOPK_FAST") || std::atoi(std::getenv("NCX_TOPK_FAST")) != 0;
        const bool det_topk = topk_fast || ((batch_decode ? row_pos[T - 1] + 1 : p0 + T) <= 8192);
        const int base_tile = idx_tile();
        int dyn_tile = batch_decode ? 1 : base_tile;
        if (!batch_decode && idx_scores_elems > 0 && p0 + T > 0) {
            const size_t fit = idx_scores_elems / (size_t)(p0 + T);
            dyn_tile = std::max(base_tile, (int)std::min<size_t>((size_t)T, fit));
            if (dyn_tile > base_tile && dyn_tile >= 32) dyn_tile = std::max(base_tile, dyn_tile & ~31);
        }
        // E9: wide verify windows (T = 9..32) use <= 8-row indexer/topk slices so sparse selection is 0-ULP identical to T = 1.
        if (record_hist && T > 8) dyn_tile = std::min(dyn_tile, 8);
        static const bool idx_fast = !std::getenv("NCX_IDX_FAST") || std::atoi(std::getenv("NCX_IDX_FAST")) != 0;
        const int smv = nc_device_sm_version(0);
        for (int t0 = 0; t0 < T; t0 += dyn_tile) {
            const int tc = std::min(dyn_tile, T - t0);
            const bool did_fast_idx = det_topk && idx_fast &&
                ncx::launch_dsa_indexer_scores_fast(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS,
                                                    drow(t0).ikc, d_idx_scores, dpos(t0), tc, IDX_HEADS, IDX_HD, smv, st);
            if (!did_fast_idx) {
                nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, drow(t0).ikc, d_idx_scores,
                                    d_idx_topk + (size_t)t0 * DSA_TOPK, dpos(t0), tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                    smv >= 80, det_topk);
            }
            if (det_topk) {
                if (topk_fast && (T <= 8 || record_hist) && ncx::launch_topk_par(d_idx_scores, dpos(t0) + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, dpos(t0), tc, DSA_TOPK,
                                                                                                 d_idx_topk_scratch, idx_topk_scratch_words, st)) {}
                else if (topk_fast) {
                    static const bool topk_mb = std::getenv("NCX_TOPK_MB") && std::atoi(std::getenv("NCX_TOPK_MB")) != 0;
                    const bool mb_ok = topk_mb && tc <= 4 && (dpos(t0)) >= DSA_TOPK &&
                        ncx::launch_topk_det_fast_mb(d_idx_scores, dpos(t0) + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, dpos(t0), tc, DSA_TOPK, st);
                    if (!mb_ok) ncx::launch_topk_det_fast(d_idx_scores, dpos(t0) + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, dpos(t0), tc, DSA_TOPK, st);
                } else {
                    ncx::launch_topk_det(d_idx_scores, dpos(t0) + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, dpos(t0), tc, DSA_TOPK, st);
                }
                pmark("dsa_topk");
            }
        }
        if (!det_topk) ncx::launch_sort_topk_rows(d_idx_topk, T, DSA_TOPK, st);
        sparse = d_idx_topk;
    }
    pmark("dsa_idx");
    if (sub_cb) { sub_cb("dsa_q", d_dsa_q, (size_t)T * ATT_HEADS * ATT_HD * 2); sub_cb("idx_scoresW", d_idx_w, (size_t)T * IDX_HEADS * 2); if (sparse) { sub_cb("idx_topk", d_idx_topk, (size_t)T * DSA_TOPK * 4); } }
