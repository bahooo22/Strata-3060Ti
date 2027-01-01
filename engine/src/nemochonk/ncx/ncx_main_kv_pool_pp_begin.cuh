// ncx: ncx_main_kv_pool_pp_begin.cuh - part 04 of the ncx_main split. Pp_begin

#pragma once

int Engine::pp_begin(int n_tokens, int tmax, bool allow_super) {
    if (pp_on) return pp_T;
    tmax = ncx::clamp_prefill_tmax(tmax, Tmax);
    if (kv_elastic && pos + n_tokens <= max_ctx) {
        if (!ensure_kv_for(pos + n_tokens)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + n_tokens); std::exit(5); }
    }
#if defined(STRATA_USE_HIP)
    if (hip_dyn_kv && pos + n_tokens <= max_ctx) kv_ensure(pos + n_tokens);
#endif
    if (std::getenv("NCX_PP_CHUNK") && pp_max <= 0) return tmax;
    const double eff_vram_gib = (vram_cap_gib > 0.0)
        ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
        : (double)arch.vram_bytes / 1073741824.0;
    if (!std::getenv("NCX_PP_CHUNK") && eff_vram_gib < 7.5) return tmax;
    const bool peer_all_resident = peer && ((size_t)tier.nhot_active + peer_expert_count >= pack.experts.size()) && (pos + n_tokens <= 65536);
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer_all_resident || split_on() || tp_on() || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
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
    // Borrow a larger d_idx_scores from the prefill arena so k_dsa_indexer_scores_fast (64x64 mma.sync) stays active past 131K/262K
    // instead of falling back to scores_tc (32x32) or non-TC scores_vec, and concurrent grid.y tiles share d.ikc in L2.
    // Zero permanent VRAM cost; restored in pp_end().
    static const int pp_idx_req = std::getenv("NCX_PP_IDX_TILE") ? std::atoi(std::getenv("NCX_PP_IDX_TILE")) : 256;
    const size_t max_end = (size_t)std::min(max_ctx, pos + n_tokens);
    const size_t base_need = row_need + extra + (allow_super && lm_env ? tab_need : 0) + lm_need + kv_mir_need;
    int pp_idx_tile = 0;
    size_t pp_idx_elems = 0, idx_need = 0;
    if (pp_idx_req >= 32 && max_end > (size_t)DSA_TOPK) {
        const size_t cur_fit = max_end ? (idx_scores_elems / max_end) : 0;
        const int cap_tile = std::min(T, pp_idx_req);
        for (int cand_tile : { cap_tile, 128, 64, 32 }) {
            if (cand_tile < 32 || cand_tile > cap_tile || (size_t)cand_tile <= cur_fit) continue;
            const size_t elems = (size_t)cand_tile * max_end;
            const size_t bytes = elems * sizeof(float) + 256;
            if ((double)(base_need + bytes) <= frac * (double)hot_span) {
                pp_idx_tile = cand_tile;
                pp_idx_elems = elems;
                idx_need = bytes;
                break;
            }
        }
        // Past 512K->1M on tighter arenas where dense 32*max_end exceeds budget, still borrow compact
        // scratch for the stride-8 filtered 64x64 mma.sync indexer (8x smaller: max(max_end/8, 64K) floats/row).
        if (pp_idx_tile == 0 && max_end >= 131072u) {
            const size_t per_row_flt = std::max<size_t>((max_end + 7u) / 8u, 65536u);
            const size_t cur_flt_fit = idx_scores_elems / per_row_flt;
            const int flt_cap = std::min(T, std::max(pp_idx_req, 512));
            for (int cand_tile : { flt_cap, 256, 128, 64 }) {
                if (cand_tile < 64 || cand_tile > flt_cap || (size_t)cand_tile <= cur_flt_fit) continue;
                const size_t elems = (size_t)cand_tile * per_row_flt;
                const size_t bytes = elems * sizeof(float) + 256;
                if ((double)(base_need + bytes) <= frac * (double)hot_span) {
                    pp_idx_tile = cand_tile;
                    pp_idx_elems = elems;
                    idx_need = bytes;
                    break;
                }
            }
        }
    }
    const size_t need = base_need + idx_need;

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
    pp_saved_idx_scores = d_idx_scores;
    pp_saved_idx_scores_elems = idx_scores_elems;
    if (pp_idx_elems > 0) {
        d_idx_scores = dalloc<float>(pp_idx_elems);
        idx_scores_elems = pp_idx_elems;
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
                if (peer && peer_own1[g]) {
                    d.base = nullptr;
                } else if (r >= 0 && r < tier.nhot_active) {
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
