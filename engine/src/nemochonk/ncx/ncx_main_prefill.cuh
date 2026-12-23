// ncx: ncx_main_prefill.cuh - part 07 of the ncx_main split. pp_end, ensure_stage, fetch_experts_batch, prefill_super/prompt
    dmode = 0;
    pp_arena_lo = start + extra;
    pp_arena_hi = start + extra + arena_used;
    pp_arena_bytes = arena_used;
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
    }
    pp_on = true;
    pp_lm_on = lm_env && (tier.nscratch >= 2);
    pp_super_had_prev = false;
    pp_T = T;
    pp_super_T = super_T;
    Tcap = T;
    pp_t_begin = now_s();
    pp_fb0 = tier.fetch_bytes;
    pp_miss0 = (long)tier.misses;
    std::fprintf(stderr, "[pp-pool] prefill chunk %d (super %d, S=%d, decode %d): %.2f GiB borrowed from %d hot slots (%d evicted, %.0f%%), %zu stg groups, %.0f ms\n",
                 T, super_T, (super_T + T - 1) / T, tmax, pp_arena_bytes / 1073741824.0, pp_evicted, (int)pp_ev.size(),
                 100.0 * (double)(hot_end - start) / (double)std::max<size_t>(1, hot_span), n_stg, 1e3 * (now_s() - t0));
    std::fprintf(stderr, "[pp-pool] + %d staging slots (%.2f GiB), scratch region now %d slots (%d/half)\n",
                 std::max(0, stage_n), (double)extra / 1073741824.0, tier.nscratch, pf_half);
    return T;
}

// give the slots back: untouched lent slots are reused directly (zero PCIe copy!); clobbered ones are batch-restored
void Engine::pp_end() {
    if (!pp_on) return;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    const double pf_s = now_s() - pp_t_begin;
    const double pf_gib = (double)(tier.fetch_bytes - pp_fb0) / 1073741824.0;
    size_t i = 0;
    row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; });
    split_slots_cap = pp_saved_split_slots_cap;
    d_arena = nullptr;
    d_pp_res_tab = nullptr;
    d_pp_stg_tabs = nullptr;
    d_lm_streams = nullptr;
    d_lm_latent = nullptr;
    d_lm_zacc = nullptr;
    d_lm_ids = nullptr;
    d_lm_wts = nullptr;
    pp_stg_groups.clear();
    pp_on = false;
    pp_lm_on = false;
    pp_super_T = 0;
    Tcap = Tmax;
    CK(cudaStreamSynchronize(stc));
    const size_t stg_written_lo = pp_borrow_start;
    const size_t stg_written_hi = (pp_stg_used_hi > pp_old_nslots)
        ? (pp_borrow_start + (size_t)(pp_stg_used_hi - pp_old_nslots) * tier.slot_bytes)
        : pp_borrow_start;
    tier.slot_off.resize((size_t)pp_old_nslots);
    tier.slot_cap.resize((size_t)pp_old_nslots);
    tier.slot_g.resize((size_t)pp_old_nslots);
    tier.last.resize((size_t)pp_old_nslots);
    slot_promo_gen.resize((size_t)pp_old_nslots, 0);
    tier.nslots = pp_old_nslots;
    tier.nscratch = pp_old_nscratch;
    const size_t fb = tier.fetch_bytes;
    std::vector<int> r_gs, r_slots;
    r_gs.reserve(pp_ev.size());
    r_slots.reserve(pp_ev.size());
    size_t reused_untouched = 0;
    for (const PPEvict& v : pp_ev) {
        const size_t slo = tier.slot_off[(size_t)v.slot];
        const size_t shi = slo + tier.slot_cap[(size_t)v.slot];
        const bool hit_stg = (stg_written_hi > stg_written_lo) && (slo < stg_written_hi && shi > stg_written_lo);
        const bool hit_arena = (slo < pp_arena_hi && shi > pp_arena_lo);
        if (hit_stg || hit_arena) {
            r_gs.push_back(v.g);
            r_slots.push_back(v.slot);
        } else {
            ++reused_untouched;
        }
        tier.res[(size_t)v.g] = v.slot;
        tier.slot_g[(size_t)v.slot] = v.g;
        tier.last[(size_t)v.slot] = v.last;
    }
    std::fill(tab_dirty.begin(), tab_dirty.end(), 1);
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    if (!r_gs.empty()) fetch_experts_batch(r_gs.data(), r_slots.data(), (int)r_gs.size(), stc);
    tier.fetch_bytes = fb;
    CK(cudaEventRecord(ev_copy, stc));
    CK(cudaStreamWaitEvent(st, ev_copy, 0));  // everything queued on the compute stream from here on sees the restored slots
    pp_t_end = now_s();
    std::fprintf(stderr, "[pp-pool] restored %zu experts (%zu reused untouched, zero copy), %.0f ms issue (prefill %.2fs since begin)\n",
                 r_gs.size(), reused_untouched, 1e3 * (now_s() - t0), pp_t_end - pp_t_begin);
    std::fprintf(stderr, "[pp-pool] PCIe during the prefill: %.2f GiB of expert slabs uploaded in %.2fs = %.2f GiB/s (%.2f GB/s) average, %ld expert copies\n",
                 pf_gib, pf_s, pf_s > 0 ? pf_gib / pf_s : 0.0, pf_s > 0 ? pf_gib * 1.073741824 / pf_s : 0.0, (long)tier.misses - pp_miss0);
    pp_ev.clear();
}

bool Engine::ensure_stage() {
    if (tier.h_stage) return true;
    if (tier.stage_unavailable) return false;
    uint8_t* stage = nullptr;
    const size_t bytes = (size_t)Tier::NSTAGE * tier.slot_bytes;
    cudaError_t rc = cudaMallocHost(&stage, bytes);
    if (rc != cudaSuccess) {
        if (stage) (void)cudaFreeHost(stage);
        (void)cudaGetLastError();
        tier.stage_unavailable = true;
        std::fprintf(stderr, "[ncx] pinned staging: %llu-byte allocation failed (%s); using synchronous source-home copies\n",
                     (unsigned long long)bytes, cudaGetErrorString(rc));
        return false;
    }
    // Publish neither the pointer nor partially initialized events unless the whole ring is ready.
    cudaEvent_t events[Tier::NSTAGE] = {};
    int made = 0;
    for (; made < Tier::NSTAGE; ++made) {
        rc = cudaEventCreateWithFlags(&events[made], cudaEventDisableTiming);
        if (rc != cudaSuccess) break;
    }
    if (made != Tier::NSTAGE) {
        for (int i = 0; i < made; ++i) (void)cudaEventDestroy(events[i]);
        (void)cudaFreeHost(stage);
        (void)cudaGetLastError();
        tier.stage_unavailable = true;
        std::fprintf(stderr, "[ncx] pinned staging: event setup failed (%s); using synchronous source-home copies\n", cudaGetErrorString(rc));
        return false;
    }
    tier.h_stage = stage;
    for (int i = 0; i < Tier::NSTAGE; ++i) tier.stage_ev[i] = events[i];
    return true;
}

void Engine::fetch_experts_batch(const int* gs, const int* slots, int count, cudaStream_t cs) {
    if (count <= 0) return;
    if (!cs) cs = st;
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    dsts.reserve((size_t)count);
    srcs.reserve((size_t)count);
    sizes.reserve((size_t)count);
    for (int i = 0; i < count; ++i) {
        const int g = gs[i], slot = slots[i];
        pp_note_stg_slot(slot);
        const ncx::Expert& x = pack.experts[(size_t)g];
        if (tier.pin_off[(size_t)g] >= 0) {
            dsts.push_back(tier.d_pool + tier.slot_off[(size_t)slot]);
            srcs.push_back(tier.h_pin + tier.pin_off[(size_t)g]);
            sizes.push_back(x.bytes);
            tier.fetch_bytes += x.bytes;
        } else {
            fetch_expert(g, slot, cs);
        }
    }
    if (dsts.empty()) return;
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    static const bool use_batch = !std::getenv("NCX_DMA_BATCH") || std::atoi(std::getenv("NCX_DMA_BATCH")) != 0;
    if (use_batch && dsts.size() > 1) {
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.srcLocHint.type = cudaMemLocationTypeHost;
        attr.dstLocHint.type = cudaMemLocationTypeDevice;
        attr.dstLocHint.id = 0;
        size_t attrIdx = 0;
        cudaError_t be = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attrIdx, 1, cs);
        if (be == cudaSuccess) return;
        (void)cudaGetLastError();
    }
#endif
    for (size_t i = 0; i < dsts.size(); ++i) {
        CK(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyHostToDevice, cs));
    }
}

void Engine::prefill_super(const int* ids, int M_tot, bool want_last_logits) {
    const int C = pp_T;
    const int S = (M_tot + C - 1) / C;
    if (pos + M_tot > max_ctx) { std::fprintf(stderr, "prefill_super: pos=%d + M=%d exceeds max_ctx=%d\n", pos, M_tot, max_ctx); std::exit(4); }
    if (kv_elastic) {
        if (!ensure_kv_for(pos + M_tot)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + M_tot); std::exit(5); }
    }
    kv_ensure(pos + M_tot);
    // Step 0: embed all S chunks into d_lm_streams (synchronize before reusing pinned h_emb_raw on c > 0)
    for (int c = 0; c < S; ++c) {
        const int off = c * C;
        const int Tc = std::min(C, M_tot - off);
        if (c > 0) CK(cudaStreamSynchronize(st));
        embed_rows(ids + off, Tc);
        nc_embed_to_wide_streams(d_emb, d_lm_streams + (size_t)off * R * H, Tc, H, R, st);
    }
    // Step 1: inter-layer double-buffered staging runner across ALL MoE layers (zero host sync!)
    static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;
    const int n_stg = (int)pp_stg_groups.size();
    int next_stg = 0;
    auto issue_stg = [&]() {
        if (next_stg >= n_stg) return;
        const int gi = next_stg++;
        const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
        const int h = grp.half;
        if (gi >= 2 || pp_super_had_prev) CK(cudaStreamWaitEvent(stc, ev_comp[h], 0));
        if (!nocopy) fetch_experts_batch(grp.gs.data(), grp.slots.data(), (int)grp.gs.size(), stc);
        for (int s : grp.slots) if (s + 1 > pp_stg_used_hi) pp_stg_used_hi = s + 1;
        tier.misses += grp.gs.size();
        tier.scratch_fetch += grp.gs.size();
        CK(cudaEventRecord(ev_cp[h], stc));
    };
#if !defined(STRATA_USE_HIP)
    issue_stg();
    issue_stg();
#endif
    float* const saved_streams = d_streams;
    const int nl = (int)L.size();
    for (int li = 0; li < nl; ++li) {
        Layer& l = L[(size_t)li];
        if (l.ffn != 2) {
            for (int c = 0; c < S; ++c) {
                const int off = c * C;
                const int Tc = std::min(C, M_tot - off);
                d_streams = d_lm_streams + (size_t)off * R * H;
                if (l.mixer) {
                    nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                    if (l.mixer == 1) run_gdp(l, Tc, true);
                    else run_dsa(l.dsa, pos + off, Tc, true);
                    qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), Tc, false, l.a_write, l.a_ret, d_mixer, nullptr);
                }
                if (l.ffn == 1) {
                    nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                    qlin(l.d_w1, d_ffn_in, Tc, d_dense_inter);
                    nc_clamped_relu2_inplace(d_dense_inter, (int64_t)Tc * 12288, CLAMP, st);
                    qlin_write(l.d_w2, d_dense_inter, Tc, false, l.f_write, l.f_ret, d_ffn_out, nullptr);
                }
            }
            continue;
        }
        // MoE layer: B1 = router + down + mixer for all S chunks in exact sequential order
        for (int c = 0; c < S; ++c) {
            const int off = c * C;
            const int Tc = std::min(C, M_tot - off);
            d_streams = d_lm_streams + (size_t)off * R * H;
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
            nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, Tc, NEXP, H, st);
            nc_moe_router_topk(d_router, l.router_bias, d_lm_ids + (size_t)off * TOPK, d_lm_wts + (size_t)off * TOPK, Tc, NEXP, TOPK, ROUTED_SCALE, true, st);
            nc_bf16_linear(cb, d_shortcut, l.down, d_lm_latent + (size_t)off * LAT, Tc, LAT, H, st);
            if (l.mixer) {
                nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                if (l.mixer == 1) run_gdp(l, Tc, true);
                else run_dsa(l.dsa, pos + off, Tc, true);
                qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), Tc, false, l.a_write, l.a_ret, d_mixer, nullptr);
            }
        }
        // B2 = routed experts: resident first, then each off-card staging group ONCE across all S chunks!
#if defined(STRATA_USE_HIP)
        if (pack.is_gguf) {
            const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
            ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
        }
#endif
        const ncx::ExpDesc* d_tab_res = d_pp_res_tab + (size_t)l.moe_slot * NEXP;
        for (int c = 0; c < S; ++c) {
            const int off = c * C;
            const int Tc = std::min(C, M_tot - off);
            ncx::launch_expert_prep(d_lm_latent + (size_t)off * LAT, Tc, xs, st);
            ncx::set_expert_rows(Tc);
            ncx::launch_expert_pairs(d_tab_res, d_lm_ids + (size_t)off * TOPK, nullptr, Tc * TOPK, TOPK, CLAMP, d_e8p, xs, st);
            ncx::launch_expert_combine_accum(d_tab_res, d_lm_ids + (size_t)off * TOPK, xs.y, d_lm_wts + (size_t)off * TOPK,
                                             Tc, TOPK, d_lm_zacc + (size_t)off * LAT, true, st);
        }
#if defined(STRATA_USE_HIP)
        if (next_stg == 0) { issue_stg(); issue_stg(); }
#endif
        const int g0 = pp_layer_g0[(size_t)l.moe_slot];
        const int gn = pp_layer_gn[(size_t)l.moe_slot];
        for (int gi = g0; gi < g0 + gn; ++gi) {
            while (next_stg <= gi) issue_stg();
            const int h = pp_stg_groups[(size_t)gi].half;
            CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
            const ncx::ExpDesc* d_tab_g = d_pp_stg_tabs + (size_t)gi * NEXP;
            for (int c = 0; c < S; ++c) {
                const int off = c * C;
                const int Tc = std::min(C, M_tot - off);
                ncx::launch_expert_prep(d_lm_latent + (size_t)off * LAT, Tc, xs, st);
                ncx::set_expert_rows(Tc);
                ncx::launch_expert_pairs(d_tab_g, d_lm_ids + (size_t)off * TOPK, nullptr, Tc * TOPK, TOPK, CLAMP, d_e8p, xs, st);
                ncx::launch_expert_combine_accum(d_tab_g, d_lm_ids + (size_t)off * TOPK, xs.y, d_lm_wts + (size_t)off * TOPK,
                                                 Tc, TOPK, d_lm_zacc + (size_t)off * LAT, false, st);
            }
            CK(cudaEventRecord(ev_comp[h], st));
            issue_stg();  // inter-layer prefetch: immediately queues gi+2 (next group of this layer or layer l+1)
        }
        // B3 = up projection + shared expert + wide write for all S chunks
        for (int c = 0; c < S; ++c) {
            const int off = c * C;
            const int Tc = std::min(C, M_tot - off);
            d_streams = d_lm_streams + (size_t)off * R * H;
            ncx::launch_f32_to_bf16(d_lm_zacc + (size_t)off * LAT, d_zroute, (size_t)Tc * LAT, st);
            nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, Tc, LAT, EPS, st);
            nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, Tc, H, LAT, st);
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.sh_w1, d_ffn_in, Tc, d_shared_inter);
            qlin_act(l.sh_w2, d_shared_inter, Tc, d_shared_out);
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, Tc, H, R, st, pack.is_gguf);
        }
    }
    d_streams = saved_streams;
    if (want_last_logits) {
        const int off = (S - 1) * C;
        const int Tc = M_tot - off;
        nc_wide_read_rmsnorm(d_lm_streams + (size_t)off * R * H, readout, final_norm, d_final_h, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
        logits(Tc - 1, 1);
    }
    pos += M_tot;
    if (n_stg > 0) pp_super_had_prev = true;
    CK(cudaGetLastError());
}

void Engine::prefill_prompt(const int* ids, int n_tokens, int tmax, bool want_last_logits) {
    const int ppc = pp_begin(n_tokens, tmax);
    if (pp_on && pp_lm_on && !prof) {
        const int step_cap = std::max(pp_T, pp_super_T);
        for (int o = 0; o < n_tokens; o += step_cap) {
            const int step = std::min(step_cap, n_tokens - o);
            prefill_super(ids + o, step, want_last_logits && (o + step == n_tokens));
        }
        return;
    }
    for (int o = 0; o < n_tokens; o += ppc) {
        const int T = std::min(ppc, n_tokens - o);
        forward(ids + o, T);
        if (want_last_logits && o + T == n_tokens) logits(T - 1, 1);
    }
}

void Engine::fetch_expert(int g, int slot, cudaStream_t cs) {
    if (!cs) cs = st;
    pp_note_stg_slot(slot);
    const ncx::Expert& x = pack.experts[(size_t)g];
    const TierHome home = source_home(g);
    if (home == HOME_PINNED) {
        // Pinned homes keep the original direct asynchronous H2D path.
        const uint8_t* src = tier.h_pin + tier.pin_off[(size_t)g];
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)slot], src, x.bytes, cudaMemcpyHostToDevice, cs));
        tier.fetch_bytes += x.bytes;
        return;
    }
    // PAGEABLE and PACK both use pinned staging. A pageable source is copied by the CPU first; only the pinned ring slot goes to CUDA.
    if (home == HOME_PACK) ++tier.ssd_reads;
    if (!ensure_stage()) {
        if (home == HOME_PACK && pack.is_gguf) {
            std::vector<uint8_t> tmp(x.bytes);
            if (!pack.pread_expert(x, tmp.data())) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
            CK(cudaMemcpy(tier.d_pool + tier.slot_off[(size_t)slot], tmp.data(), x.bytes, cudaMemcpyHostToDevice));
        } else {
            // cudaMemcpy accepts ordinary pageable and mapped PACK sources and performs its own driver staging.
            const uint8_t* src = home == HOME_PAGEABLE ? tier.h_pageable.data() + tier.pageable_off[(size_t)g]
                                                       : pack.map + x.off;
            CK(cudaMemcpy(tier.d_pool + tier.slot_off[(size_t)slot], src, x.bytes, cudaMemcpyHostToDevice));
        }
        tier.fetch_bytes += x.bytes;
        return;
    }
    const int si = tier.stage_cur;
    tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
    if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));  // the previous H2D must finish before this pinned slot is overwritten
    uint8_t* hb = tier.h_stage + (size_t)si * tier.slot_bytes;
    if (home == HOME_PAGEABLE) std::memcpy(hb, tier.h_pageable.data() + tier.pageable_off[(size_t)g], x.bytes);
    else if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
    CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)slot], hb, x.bytes, cudaMemcpyHostToDevice, cs));
    CK(cudaEventRecord(tier.stage_ev[si], cs));
    tier.stage_used[si] = true;
    tier.fetch_bytes += x.bytes;
}

// Prefill copy group with host-side readahead: direct pinned copies stay direct, while pageable/PACK sources fill pinned
// staging slots in parallel ahead of their in-order H2D enqueue on stc.
void Engine::fetch_prefill_readahead(const int* experts, int count, int base_g, int slot0) {
    PPReadPool::Job jobs[Tier::NSTAGE];
    int head = 0, tail = 0, outstanding = 0;
    bool read_ok = true;
    auto finish = [&](bool enqueue) {
        PPReadPool::Job& j = jobs[head];
        const bool ok = pp_read_pool->wait(&j);
        head = (head + 1) % Tier::NSTAGE;
        --outstanding;
        if (!ok) return false;
        if (!enqueue) return true;
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)j.slot], j.dst, j.bytes, cudaMemcpyHostToDevice, stc));
        CK(cudaEventRecord(tier.stage_ev[j.stage], stc));
        tier.stage_used[j.stage] = true;
        tier.fetch_bytes += j.bytes;
        return true;
    };
    for (int i = 0; i < count && read_ok; ++i) {
        pp_note_stg_slot(slot0 + i);
        const int g = base_g + experts[i];
        const ncx::Expert& x = pack.experts[(size_t)g];
        const TierHome home = source_home(g);
        if (home == HOME_PINNED) { fetch_expert(g, slot0 + i, stc); continue; }
        if (outstanding == Tier::NSTAGE && !finish(true)) { read_ok = false; break; }
        if (!ensure_stage()) { fetch_expert(g, slot0 + i, stc); continue; }
        const int si = tier.stage_cur;
        tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
        if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));
        PPReadPool::Job& j = jobs[tail];
        tail = (tail + 1) % Tier::NSTAGE;
        j = PPReadPool::Job{};
        j.home = home;
        j.slot = slot0 + i;
        j.stage = si;
        j.dst = tier.h_stage + (size_t)si * tier.slot_bytes;
        j.bytes = x.bytes;
        if (home == HOME_PACK) { j.pack = &pack; j.exp = &x; j.off = x.off; ++tier.ssd_reads; }
        else j.src = tier.h_pageable.data() + tier.pageable_off[(size_t)g];
        if (!pp_read_pool) pp_read_pool.reset(new PPReadPool);
        pp_read_pool->submit(&j);
        ++outstanding;
    }
    while (outstanding) if (!finish(read_ok)) read_ok = false;
    if (!read_ok) {
        pp_read_pool.reset();
        std::fprintf(stderr, "expert read failed\n");
        std::exit(8);
    }
}

// least recently used slot that is not protected, weighted by kLayerSlotWeights[28] (hot region only unless allow_scratch)
int Engine::pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need) {
    const int lo = hot_region ? 0 : tier.nhot;
    const int hi = hot_region ? tier.nhot_active : tier.nslots;
    // slots are exact-size: take the highest weighted-age slot of the same size class first, else any slot that is large enough.
    // When keep_homeless is active (#10665), prefer evicting RAM-backed slots before VRAM-only (HOME_PACK) slots, falling back if none exist.
    auto scan = [&](bool skip_homeless) -> int {
        int best = -1, best_any = -1;
        double ba = -1.0, ba_any = -1.0;
        for (int s = lo; s < hi; ++s) {
            if (protect[(size_t)s]) continue;
            if (hot_region && (size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
            const uint32_t cap = tier.slot_cap[(size_t)s];
            if (cap < need) continue;
            const int g = tier.slot_g[(size_t)s];
            if (skip_homeless && g >= 0 && source_home(g) == HOME_PACK) continue;
            double age = 1e30;  // free slot always wins
            if (g >= 0) {
                const uint64_t lu = tier.last[(size_t)s];
                const double raw_age = (tier.clock > lu) ? (double)(tier.clock - lu) : 0.0;
                const double inv_w = hot_region ? (double)layer_slot_inv_weight(g / NEXP) : 1.0;
                age = raw_age * inv_w;
            }
            if (cap == need) { if (age > ba) { ba = age; best = s; } }
            else if (age > ba_any) { ba_any = age; best_any = s; }
        }
        return best >= 0 ? best : best_any;
    };
    if (keep_homeless && hot_region) {
        const int v = scan(true);
        if (v >= 0) return v;
    }
    return scan(false);
}

// Heat-density victim selection (lowest heat / slab_bytes among unprotected hot slots, tie-broken by LRU).
int Engine::pick_victim_heat(const std::vector<char>& protect, uint32_t need) {
    auto scan = [&](bool skip_homeless) -> int {
        int best = -1, best_any = -1;
        double bs = 1e30, bs_any = 1e30;
        uint64_t bl = ~0ull, bl_any = ~0ull;
        for (int s = 0; s < tier.nhot_active; ++s) {
            if (protect[(size_t)s]) continue;
            if ((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
            const uint32_t cap = tier.slot_cap[(size_t)s];
            if (cap < need) continue;
            const int gv = tier.slot_g[(size_t)s];
            if (skip_homeless && gv >= 0 && source_home(gv) == HOME_PACK) continue;
            const double sc = gv < 0 ? -1.0 : (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
            const uint64_t lu = tier.last[(size_t)s];
            if (cap == need) {
                if (sc < bs || (sc == bs && lu < bl)) { bs = sc; bl = lu; best = s; }
            } else {
                if (sc < bs_any || (sc == bs_any && lu < bl_any)) { bs_any = sc; bl_any = lu; best_any = s; }
            }
        }
        return best >= 0 ? best : best_any;
    };
    if (keep_homeless) {
        const int v = scan(true);
        if (v >= 0) return v;
    }
    return scan(false);
}

// Async background VRAM promotion on stc (zero current-token stall): promotes CPU-computed misses whose
// decayed heat-density beats the coldest unprotected VRAM hot slot by admit_margin.
void Engine::enqueue_async_promos(Layer& l, const std::vector<int>& candidates, std::vector<char>& protect) {
    if (!async_promo || promo_budget <= 0 || candidates.empty() || tier.nhot_active <= 0 || !stc) return;
    const int base_g = l.moe_slot * NEXP;
    std::vector<int> ranked = candidates;
    std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
        const int ga = base_g + a, gb = base_g + b;
        const double da = (double)tier.heat[(size_t)ga] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)ga].bytes);
        const double db = (double)tier.heat[(size_t)gb] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gb].bytes);
        return da > db;
    });
    int admitted = 0;
    bool did_promo = false;
    for (int e : ranked) {
        if (admitted >= promo_budget) break;
        const int g = base_g + e;
        if (tier.res[(size_t)g] >= 0) continue;
        if (tier.heat[(size_t)g] < 1.5f && tier.miss_heat[(size_t)g] < 2) continue;
        const uint32_t bytes_g = pack.experts[(size_t)g].bytes;
        const int s = pick_victim_heat(protect, bytes_g);
        if (s < 0) continue;
        const int gv = tier.slot_g[(size_t)s];
        if (gv >= 0) {
            const double dg = (double)tier.heat[(size_t)g] / (double)std::max<uint32_t>(1u, bytes_g);
            const double dv = (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
            if (dg <= dv * (double)admit_margin) continue;
        }
        protect[(size_t)s] = 1;
        if ((size_t)s < slot_promo_gen.size()) slot_promo_gen[(size_t)s] = promo_gen;
        if (gv >= 0) {
            tier.res[(size_t)gv] = -1;
            tab_dirty[(size_t)(gv / NEXP)] = 1;
        }
        fetch_expert(g, s, stc);
        tier.res[(size_t)g] = s;
        tier.slot_g[(size_t)s] = g;
        tier.last[(size_t)s] = tier.clock++;
        tier.miss_heat[(size_t)g] = 0;
        tab_dirty[(size_t)l.moe_slot] = 1;
        ++admitted;
        did_promo = true;
    }
    if (did_promo) {
        CK(cudaEventRecord(ev_promo[(size_t)l.moe_slot], stc));
        promo_pending[(size_t)l.moe_slot] = 1;
    }
}

// MoE routed branch in POOL mode: needs the router ids on the host
void Engine::pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T) {
    // sp-moe: a decode step (T <= 8) stages the table and the pair list in PINNED ring buffers: cudaMemcpyAsync from pageable memory is staged by the driver and
    // blocks the host for ~10-20 us each (2 per layer, 28 layers), while the GPU idles behind it. The ring is safe because the host waits for the router ids of every layer
    // (all earlier copies have run by then) and a layer makes at most 3 calls. Prefill groups keep the pageable path (several groups per layer, no wait between them).
    // A filtered pool may have just one slot large enough for a miss. Multi-row
    // decode can then issue more groups than the 16 entries of the pinned ring.
    const bool ring = (T <= 8) && h_tab_ring != nullptr && (!peer || T == 1 || tier.nhot_active >= 16);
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
#if defined(STRATA_USE_HIP)
    if (pack.is_gguf) {
        const auto& dm = h_tab_meta[(size_t)base_g];
        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
    }
#endif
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
