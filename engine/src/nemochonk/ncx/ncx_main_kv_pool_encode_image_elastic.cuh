// ncx: ncx_main_kv_pool_encode_image_elastic.cuh - part 03 of the ncx_main split. Encode_image_elastic

#pragma once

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

    const size_t need_act = vis.scratch_bytes_for(h, w);
    if (sc.borrowed_inplace && vis.vram_bytes() > 0 && need_act > vis.arena_act_capacity()) {
        // Multi-image batch stepped up to a larger image: re-borrow a larger arena instead of spilling to cudaMalloc (#12592).
        vis.unload_gpu();
        vision_restore_vram();
        sc.borrowed_inplace = false;
    }

    const size_t est_w = (ondemand && vis.vram_bytes() == 0) ? vis.estimated_weight_bytes() : 0;
    const size_t held_act = vis.scratch_bytes_held();
    const size_t margin = ondemand ? (256ull << 20) : (128ull << 20);
    const size_t need_extra = est_w + (need_act > held_act ? (need_act - held_act) : 0);
    const size_t want_arena = vis.estimated_weight_bytes() + (need_act > 0 ? (need_act + (32ull << 20)) : (512ull << 20));
    bool skip_budget_oom = false;

    if (need_extra > 0) {
        if (held_act > 0 && need_act > held_act) vis.release_scratch();
        size_t fb = 0, tb = 0;
        const size_t eff_fb = budget_free_vram(&fb, &tb);
        if (eff_fb < need_extra + margin) {
            // Prefer zero-VMM-churn in-place expert-pool tail borrow when weights aren't loaded yet
            // (works on BOTH CUDA and non-VMM AMD HIP, respects --vram-gib / display reserve, and re-seeds on restore; #12592).
            if (ondemand && vis.vram_bytes() == 0 && !sc.borrowed_inplace && !sc.borrowed_vmm && !tier.full && tier.d_pool && tier.nhot_active > 0) {
                void* vis_arena_ptr = nullptr;
                size_t vis_arena_bytes = 0;
                if (vision_borrow_vram(want_arena, &vis_arena_ptr, &vis_arena_bytes) && vis_arena_ptr && vis_arena_bytes > 0) {
                    const bool strict = (vis_arena_bytes >= want_arena) || (eff_fb < (192ull << 20)) || (vram_cap_gib > 0.0);
                    if (strict && vis_arena_bytes < vis.estimated_weight_bytes()) {
                        // Even shedding the entire expert pool cannot fit ViT weights inside VRAM budget; avoid raiding display VRAM.
                        vision_restore_vram();
                    } else {
                        vis.set_borrow_arena(vis_arena_ptr, vis_arena_bytes, strict);
                        sc.borrowed_inplace = true;
                    }
                }
            }
            if (!sc.borrowed_inplace && pool_elastic && !pp_on) {
                shrink_hot_pool_for_kv(need_extra + margin - eff_fb, ondemand ? "Dynamic Elastic GPU vision" : "GPU vision");
                if (pool_arena.mapped_bytes() < sc.prev_mapped) sc.borrowed_vmm = true;
            }
            if (!sc.borrowed_inplace && !sc.borrowed_vmm && ondemand && vis.vram_bytes() == 0 && vram_cap_gib > 0.0 && eff_fb < need_extra) {
                // Respect --vram-gib strictly: never attempt doomed cudaMalloc into Linux desktop / display framebuffer headroom (#12592).
                skip_budget_oom = true;
                err = "out of memory (vision exceeds --vram-gib budget with no borrowable expert pool)";
            }
        }
    }

    if (ondemand && vis.vram_bytes() == 0) {
        if (skip_budget_oom || !vis.ensure_gpu_loaded(err)) {
            const bool oom = err.find("out of memory") != std::string::npos;
            if (sc.borrowed_inplace) {
                vis.unload_gpu();
                vision_restore_vram();
                sc.borrowed_inplace = false;
            } else if (oom && !skip_budget_oom && !tier.full && tier.d_pool && tier.nhot_active > 0) {
                vis.unload_gpu();
                void* vis_arena_ptr = nullptr;
                size_t vis_arena_bytes = 0;
                if (vision_borrow_vram(want_arena, &vis_arena_ptr, &vis_arena_bytes, /*force=*/true) &&
                    vis_arena_ptr && vis_arena_bytes >= vis.estimated_weight_bytes()) {
                    vis.set_borrow_arena(vis_arena_ptr, vis_arena_bytes, /*strict=*/true);
                    sc.borrowed_inplace = true;
                    err.clear();
                    if (!vis.ensure_gpu_loaded(err)) {
                        vis.unload_gpu();
                        vision_restore_vram();
                        sc.borrowed_inplace = false;
                    }
                } else if (vis_arena_ptr) {
                    vision_restore_vram();
                }
            }
            if (vis.vram_bytes() == 0 && oom && pool_elastic && !pp_on) {
                size_t fb = 0, tb = 0;
                const size_t eff_fb = budget_free_vram(&fb, &tb);
                const size_t want_w = vis.estimated_weight_bytes() + (512ull << 20);
                const size_t before = pool_arena.mapped_bytes();
                shrink_hot_pool_for_kv(eff_fb < want_w ? (want_w - eff_fb) : (512ull << 20), "Dynamic Elastic GPU vision weights retry");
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

    if (err != "cancelled" && err.find("out of memory") != std::string::npos && !sc.borrowed_inplace) {
        if (ondemand && !tier.full && tier.d_pool && tier.nhot_active > 0) {
            vis.unload_gpu();
            void* vis_arena_ptr = nullptr;
            size_t vis_arena_bytes = 0;
            if (vision_borrow_vram(want_arena, &vis_arena_ptr, &vis_arena_bytes, /*force=*/true) &&
                vis_arena_ptr && vis_arena_bytes >= vis.estimated_weight_bytes()) {
                vis.set_borrow_arena(vis_arena_ptr, vis_arena_bytes, /*strict=*/true);
                sc.borrowed_inplace = true;
                err.clear();
                if (vis.ensure_gpu_loaded(err) && vis.encode(chw, h, w, out, gh, gw, err, cancel_fn)) {
                    const size_t cur_v = vis.vram_bytes();
                    if (cur_v > sc.peak_vram_bytes) sc.peak_vram_bytes = cur_v;
                    return true;
                }
                vis.unload_gpu();
                vision_restore_vram();
                sc.borrowed_inplace = false;
            } else if (vis_arena_ptr) {
                vision_restore_vram();
            }
        }
        if (pool_elastic && !pp_on) {
            vis.release_scratch();
            size_t fb = 0, tb = 0;
            const size_t eff_fb = budget_free_vram(&fb, &tb);
            const size_t extra = (need_act > 0 ? need_act : (512ull << 20)) + (256ull << 20);
            const size_t want = eff_fb < extra ? (extra - eff_fb) : (256ull << 20);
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
    }
    return false;
}
void Engine::clear_slot(int slot) {
    const size_t dq6 = (size_t)gdp_dq() * 6;
    const size_t dk6 = (size_t)gdp_dk() * 6;
    const size_t dv6 = (size_t)gdp_dv() * 6;
    const size_t ssm_b = (size_t)gdp_heads() * GDP_V * GDP_QK * 4;
    for (auto& l : L) {
        if (l.mixer == 1) {
            const auto state = l.gdp.state(slot);
            CK(cudaMemsetAsync(state.q_conv, 0, dq6, st));
            CK(cudaMemsetAsync(state.k_conv, 0, dk6, st));
            CK(cudaMemsetAsync(state.v_conv, 0, dv6, st));
            CK(cudaMemsetAsync(state.ssm, 0, ssm_b, st));
        } else if (l.mixer == 2 && kv_stream_on && l.dsa.kv_stream.h_kc) {
            l.dsa.kv_stream.reset_hot_cache(st);
        }
    }
}
void Engine::trim_slot(int i, int keep, bool restore) {
    if (!kv_elastic) return;
    auto& arena = slot_kv(i);
    const size_t before = arena.mapped_bytes();
    if (!before) return;
    // A cancelled prefill can still have queued writes to this slot.
    CK(cudaStreamSynchronize(st));
    if (pool_elastic && tier.nhot_active < tier.nhot && pool_arena.chunk_size() == pool_arena.granule()) {
        arena.shrink_with(keep, [&](auto h) { return pool_arena.give_chunk(h); });
    } else {
        arena.shrink(keep);
    }
#if defined(STRATA_USE_HIP)
    if (keep == 0 && arena.rotate_vas()) {
        const bool use_planar = sm120_kv_planar && (kv_type == NcKvType::Q8_0 || kv_type == NcKvType::FP8);
        size_t ridx = 0;
        for (auto& ly : L) {
            if (ly.mixer != 2) continue;
            Dsa& d = ly.dsa;
            d.kc = arena.region_va(ridx++);
            d.vc = arena.region_va(ridx++);
            if (use_planar) {
                d.ks = arena.region_va(ridx++);
                d.vs = arena.region_va(ridx++);
            }
            d.ikc = (bf16*)arena.region_va(ridx++);
            if (sm120_idx_on) d.ikc_f16 = arena.region_va(ridx++);
        }
        // Invalidate any captured hipGraphs that may have baked old KV pointers.
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();
    }
#endif
    const size_t after = arena.mapped_bytes();
    if (after == before) return;
    kv_logged = 0;
    if (restore) restore_hot_pool_after_kv();
    if (sm120_overlap_on) refresh_sm120_overlap_tables();
    std::fprintf(stderr, "[kv] slot %d: unmapped %.3f GiB (mapped now %.3f GiB), hot slots %d\n",
                 i, (before - after) / 1073741824.0, after / 1073741824.0, tier.nhot_active);
}
size_t Engine::trim_kv_for(int keep_tokens) {
    if (!kv_elastic || pp_on || kv_arena.granule() == 0) return 0;
    const size_t raw_keep = (size_t)std::max(pos, std::max(0, keep_tokens));
    // Preserve the same +256 split-KV / indexer tile alignment margin as ensure_kv_for() when keeping live tokens.
    const size_t safe_keep = raw_keep > 0 ? std::min<size_t>((size_t)max_ctx, raw_keep + 256u) : 0u;
    const size_t before = kv_arena.mapped_bytes();
    if (before == 0 || kv_arena.bytes_reclaimable(safe_keep) == 0) return 0;

    // A checkpoint rewind can leave physical KV pages mapped beyond the restored position.
    // Synchronize every stream before unmapping them, and return borrowed granules to the
    // expert pool when the pool can accept them directly.
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    const size_t ret_before = kv_arena.returned_chunks();
    if (pool_elastic && tier.nhot_active < tier.nhot &&
        pool_arena.chunk_size() == pool_arena.granule()) {
        kv_arena.shrink_with(safe_keep, [&](auto h) { return pool_arena.give_chunk(h); });
    } else {
        kv_arena.shrink(safe_keep);
    }
    const size_t after = kv_arena.mapped_bytes();
#if defined(STRATA_USE_HIP)
    if (before > 0 && after == 0 && kv_arena.rotate_vas()) {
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
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();
    }
#endif
    const size_t freed = before - after;
    if (freed > 0) {
        const size_t returned = kv_arena.returned_chunks() - ret_before;
        kv_logged = after;
        std::fprintf(stderr, "[kv] elastic trim: pos %d (keep %zu) freed %.3f GiB (mapped %.3f -> %.3f GiB, returned %zu chunks)\n",
                     pos, safe_keep, freed / 1073741824.0, before / 1073741824.0, after / 1073741824.0, returned);
        restore_hot_pool_after_kv();
        if (sm120_overlap_on) refresh_sm120_overlap_tables();
    }
    return freed;
}

bool Engine::ensure_kv_for(int tokens, int slot) {
    const int owner = slot < 0 ? prefill_slot : slot;
    auto& arena = slot_kv(owner);
    if (!kv_elastic) return true;
    // Small margin covers split-KV / indexer tile alignment past the last valid position without overshooting max_ctx.
    const size_t eff_tokens = (size_t)std::min(max_ctx, tokens + 256);
    const size_t need_kv = arena.bytes_needed(eff_tokens);
    if (need_kv > 0) {
#if defined(STRATA_USE_HIP)
        const size_t margin = 256ull << 20;  // AMDKFD VMM page-table + BO headroom
#else
        const size_t margin = KV_HEADROOM;
#endif
        const bool force_borrow = std::getenv("NCX_KV_GROW_FORCE_BORROW") != nullptr &&
                                  std::atoi(std::getenv("NCX_KV_GROW_FORCE_BORROW")) != 0;
        bool reclaimed = false;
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
        if (fb < need_kv + margin && reclaim_idle && pool_elastic && !pp_on) {
            const int soft_floor = (tier.nhot * 3) / 4;
            while (fb < need_kv + margin && tier.nhot_active > soft_floor) {
                const int before = tier.nhot_active;
                shrink_hot_pool_for_kv(need_kv + margin - fb, "KV growth", soft_floor);
                if (tier.nhot_active >= before) break;
                ncx_mem_info(&fb, &tb);
            }
        }
        while (fb < need_kv + margin && reclaim_idle && reclaim_idle(owner)) {
            reclaimed = true;
            ncx_mem_info(&fb, &tb);
        }
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        // A 128 MiB cudaMemGetInfo margin lets the process reach within ~1.9 GiB of the adapter's dedicated total once the KV is
        // several GiB; WDDM then pages engine memory to system RAM (the #11895 slow state: k_iq_tc_w1 13-30x slower). Keep
        // kv_headroom + 1.25 GiB of the dedicated total unused by this process and >= 256 MiB of the current DXGI budget free
        // when the KV grows; the 1.25 GiB also absorbs a ~400 MiB mid-prefill budget drop.
        size_t usage_take = 0, usage_cap = 0, usage_now = 0;
        if (pool_elastic && !pp_on && tier.nhot > 0 && !arch.integrated) {
            strata::platform::VramSnapshot ws;
            if (wddm_snapshot(&ws)) {
                const size_t total = (size_t)(ws.driver_total ? ws.driver_total : ws.adapter_total);
                if (total > 0) {
                    const size_t reserve = kv_headroom + (1280ull << 20);
                    size_t cap = total > reserve ? total - reserve : 0;
                    const size_t bmargin = 256ull << 20;
                    if ((size_t)ws.dxgi_budget > bmargin && cap > 0) cap = std::min(cap, (size_t)ws.dxgi_budget - bmargin);
                    if (cap > 0) {
                        usage_cap = cap;
                        usage_now = (size_t)ws.dxgi_usage;
                        const size_t projected = usage_now + need_kv;
                        if (projected > cap) {
                            usage_take = projected - cap;
                            // Never take more than down to a quarter of the hot slots just for this ceiling.
                            const size_t floor_slots = std::max<size_t>(64, (size_t)tier.nhot / 4);
                            if (floor_slots < (size_t)tier.nhot) {
                                const size_t floor_end = tier.slot_off[floor_slots - 1] + tier.slot_cap[floor_slots - 1];
                                const size_t max_extra = pool_arena.trimmable(floor_end);
                                if (usage_take > max_extra) usage_take = max_extra;
                            } else {
                                usage_take = 0;
                            }
                        }
                    }
                }
            }
        }
#endif
        size_t take = 0;
        if (fb < need_kv + kv_headroom && pool_elastic && !pp_on && tier.nhot > 0) {
            // The KV and the margin must fit; the rest of the headroom is only taken while at least half of the hot slots stay.
            const size_t must = need_kv + margin > fb ? need_kv + margin - fb : 0;
            const size_t want = need_kv + kv_headroom - fb;
            const size_t last = (size_t)((tier.nhot + 1) / 2 - 1);  // last protected slot
            const size_t spare = pool_arena.trimmable(tier.slot_off[last] + tier.slot_cap[last]);
            take = std::max(must, std::min(want, spare));
        }
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        if (usage_take > take) take = usage_take;
#endif
        if (take > 0 && pool_elastic && !pp_on && tier.nhot > 0) {
            shrink_hot_pool_for_kv(take);
            ncx_mem_info(&fb, &tb);
        }
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        // Fresh (driver) chunk allocations for this growth may use the space above kv_headroom, but must also stay below the
        // usage ceiling: at most the shrink just made plus whatever is still free under the cap.
        size_t fresh_left = ~(size_t)0;
        if (usage_cap > 0) fresh_left = (usage_cap > usage_now ? usage_cap - usage_now : 0) + take;
#endif
        const int old_nhot = tier.nhot_active;
        const size_t gran = pool_elastic ? pool_arena.granule() : 0;
        const size_t scratch_end = (size_t)tier.nscratch * tier.slot_bytes;
        const size_t before_borrowed = arena.borrowed_chunks();
        // When PoolArena uses uniform coarse chunks (e.g. HIP 64 MiB BOs) and cannot hand off 2 MiB handles directly,
        // proactively trim tail chunks before arena.ensure_with() so hipMemCreate/cuMemCreate never hits mid-loop OOM.
        if (pool_elastic && !pp_on && !pool_arena.can_take_chunk(scratch_end) && fb < need_kv + margin) {
            const size_t deficit = (need_kv + margin) - fb;
            shrink_hot_pool_for_kv(deficit);
            ncx_mem_info(&fb, &tb);
        }
        bool streams_synced = false;
        size_t fb_rem = fb;
        const size_t fresh_keep = std::max(margin, kv_headroom);  // free VRAM a fresh KV chunk must leave behind
        auto take_from_pool = [&]() -> ncx::KvArena::Handle {
            if (!pool_elastic || pp_on || gran == 0) return ncx::KvArena::Handle{};
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
            const bool fresh_ok = !force_borrow && fb_rem >= gran + fresh_keep && fresh_left >= gran;
#else
            const bool fresh_ok = !force_borrow && fb_rem >= gran + fresh_keep;
#endif
            if (fresh_ok) {
                fb_rem -= gran;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
                if (fresh_left != ~(size_t)0) fresh_left -= gran;
#endif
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

        bool ok = arena.ensure_with(eff_tokens, take_from_pool);
        while (!ok && reclaim_idle && reclaim_idle(owner)) {
            reclaimed = true;
            ncx_mem_info(&fb_rem, &tb);
            ok = arena.ensure_with(eff_tokens, take_from_pool);
        }
        if (!ok && r4_extra_active) {
            evict_r4_extra();
            ok = arena.ensure_with(eff_tokens, take_from_pool);
        }
        if (!ok && pool_elastic && !pp_on) {
            // If fine tail chunks were exhausted or free VRAM dropped mid-ensure, force-borrow remaining chunks or trim coarse tail.
            fb_rem = 0;
            if (pool_arena.can_take_chunk(scratch_end)) {
                ok = arena.ensure_with(eff_tokens, take_from_pool);
            }
            if (!ok) {
                const size_t rem_need = arena.bytes_needed(eff_tokens);
                shrink_hot_pool_for_kv(rem_need + (256ull << 20));
                ok = arena.ensure(eff_tokens);
            }
            if (!ok) {
                const size_t rem_need = arena.bytes_needed(eff_tokens);
                shrink_hot_pool_for_kv(rem_need + (512ull << 20));
                ok = arena.ensure(eff_tokens);
            }
        }
        const size_t borrowed_now = arena.borrowed_chunks() - before_borrowed;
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
        if (reclaimed && pool_elastic && !pp_on) restore_hot_pool_after_kv();
    }
    const size_t m = arena.mapped_bytes();
    if (batch_slots > 1 && need_kv && std::getenv("NCX_EKV_LOG"))
        std::fprintf(stderr, "[kv] slot %d: %d tokens, %zu bytes mapped, hot slots %d\n",
                     slot < 0 ? prefill_slot : slot, tokens, m, tier.nhot_active);
    if (m >= kv_logged + (128ull << 20) || (kv_logged == 0 && m > 0)) {
        kv_logged = m;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        std::fprintf(stderr, "[kv] pos %d: mapped %.3f GiB of %.2f GiB reserved; device used %.2f GiB\n", tokens, m / 1073741824.0,
                     arena.reserved_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
    }
    return true;
}

// sp-pp-pool + Milestone 1 + P07/P15: borrow the row scratch + layer-major super-batch buffers + static ExpDesc staging plan
// from the coldest hot expert slots. Returns the per-chunk size C (Tmax when borrow is not possible / not useful).
