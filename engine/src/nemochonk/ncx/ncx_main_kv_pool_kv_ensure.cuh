// ncx: ncx_main_kv_pool_kv_ensure.cuh - part 02 of the ncx_main split. Kv_ensure

#pragma once

void Engine::kv_ensure(int upto) {
#if defined(STRATA_USE_HIP)
    if (hip_dyn_kv && upto > kv_cap_ctx) {
        int new_cap = kv_cap_ctx > 0 ? kv_cap_ctx : 8192;
        while (new_cap < upto && new_cap < max_ctx) new_cap = std::min(max_ctx, new_cap * 2);
        if (new_cap < upto) new_cap = std::min(max_ctx, upto);
        const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
        const size_t ik_rb = (size_t)IDX_HD * sizeof(bf16);
        const size_t kc_b = ((size_t)new_cap * kv_rb + 255u) & ~size_t{255};
        const size_t ik_b = ((size_t)new_cap * ik_rb + 255u) & ~size_t{255};
        const size_t layer_b = 2u * kc_b + ik_b;
        size_t n_dsa = 0;
        for (const auto& l : L) if (l.mixer == 2) ++n_dsa;
        const size_t total_need = n_dsa * layer_b + 512u;

        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (st3) CK(cudaStreamSynchronize(st3));
        if (stc) CK(cudaStreamSynchronize(stc));
        std::fill(promo_pending.begin(), promo_pending.end(), 0);
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();

        size_t fb = 0, tb = 0;
        const size_t eff_fb = budget_free_vram(&fb, &tb);

        // Path 1: direct hipMalloc when budget-free VRAM headroom is ample (e.g. tier.full or large cards) and not already pool-borrowed.
        if (!hip_dyn_kv_borrowed && eff_fb >= total_need + (256ull << 20)) {
            std::vector<void*> nkc_v(n_dsa, nullptr), nvc_v(n_dsa, nullptr);
            std::vector<bf16*> nikc_v(n_dsa, nullptr);
            bool ok = true;
            for (size_t di = 0; di < n_dsa; ++di) {
                if (cudaMalloc(&nkc_v[di], kc_b) != cudaSuccess ||
                    cudaMalloc(&nvc_v[di], kc_b) != cudaSuccess ||
                    cudaMalloc(&nikc_v[di], ik_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ok = false;
                    break;
                }
            }
            if (ok) {
                size_t di = 0;
                for (auto& l : L) {
                    if (l.mixer != 2) continue;
                    Dsa& d = l.dsa;
                    if (pos > 0 && d.kc && d.vc && d.ikc) {
                        CK(cudaMemcpyAsync(nkc_v[di], d.kc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(nvc_v[di], d.vc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(nikc_v[di], d.ikc, (size_t)pos * ik_rb, cudaMemcpyDeviceToDevice, st));
                        CK(cudaStreamSynchronize(st));
                    }
                    if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
                    if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
                    if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
                    d.kc = nkc_v[di];
                    d.vc = nvc_v[di];
                    d.ikc = nikc_v[di];
                    ++di;
                }
                kv_cap_ctx = new_cap;
                std::fprintf(stderr, "[kv] dynamic HIP KV grown to %d tokens (%.2f MiB hipMalloc)\n",
                             kv_cap_ctx, (double)(n_dsa * layer_b) / 1048576.0);
                return;
            }
            for (size_t di = 0; di < n_dsa; ++di) {
                if (nkc_v[di]) (void)cudaFree(nkc_v[di]);
                if (nvc_v[di]) (void)cudaFree(nvc_v[di]);
                if (nikc_v[di]) (void)cudaFree(nikc_v[di]);
            }
        }

        // Path 2: elastic in-place borrow from expert-pool tail (0 static idle VRAM, 0 VMM churn, 0 extra VRAM peak).
        if (!tier.full && !tier.direct_pin && tier.d_pool && !pp_on && (tier.nhot_active > 0 || hip_dyn_kv_borrowed)) {
            std::vector<uint8_t> h_k, h_v, h_ik;
            if (pos > 0) {
                h_k.resize(n_dsa * (size_t)pos * kv_rb);
                h_v.resize(n_dsa * (size_t)pos * kv_rb);
                h_ik.resize(n_dsa * (size_t)pos * ik_rb);
                size_t di = 0;
                for (const auto& l : L) {
                    if (l.mixer != 2) continue;
                    const Dsa& d = l.dsa;
                    CK(cudaMemcpy(h_k.data() + di * (size_t)pos * kv_rb, d.kc, (size_t)pos * kv_rb, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h_v.data() + di * (size_t)pos * kv_rb, d.vc, (size_t)pos * kv_rb, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h_ik.data() + di * (size_t)pos * ik_rb, d.ikc, (size_t)pos * ik_rb, cudaMemcpyDeviceToHost));
                    ++di;
                }
            }
            const int before_nhot = tier.nhot_active;
            if (!hip_dyn_kv_borrowed) {
                for (auto& l : L) {
                    if (l.mixer != 2) continue;
                    Dsa& d = l.dsa;
                    if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
                    if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
                    if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
                }
                kv_old_nhot = tier.nhot_active;
                kv_pool_end = tier.slot_off[(size_t)kv_old_nhot - 1] + tier.slot_cap[(size_t)kv_old_nhot - 1];
                kv_pool_lo = kv_pool_end;
                kv_ev.clear();
            }
            int nh = tier.nhot_active;
            while (nh > 0) {
                const size_t al = (kv_pool_lo + 255u) & ~size_t{255};
                if (kv_pool_end > al && kv_pool_end - al >= total_need) break;
                --nh;
                const int g = tier.slot_g[(size_t)nh];
                if (g >= 0) {
                    kv_ev.push_back(VisEvict{nh, g, tier.last[(size_t)nh]});
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)nh] = -1;
                    tier.last[(size_t)nh] = 0;
                    tab_dirty[(size_t)(g / NEXP)] = 1;
                }
                kv_pool_lo = tier.slot_off[(size_t)nh];
            }
            const size_t aligned_lo = (kv_pool_lo + 255u) & ~size_t{255};
            if (kv_pool_end > aligned_lo && kv_pool_end - aligned_lo >= total_need) {
                tier.nhot_active = nh;
                vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
                if (d_tab_all) {
                    for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
                        if (tab_dirty[sl]) tab_flush((int)sl);
                    CK(cudaStreamSynchronize(st));
                }
                uint8_t* ptr = tier.d_pool + aligned_lo;
                size_t di = 0;
                for (auto& l : L) {
                    if (l.mixer != 2) continue;
                    Dsa& d = l.dsa;
                    d.kc = ptr; ptr += kc_b;
                    d.vc = ptr; ptr += kc_b;
                    d.ikc = reinterpret_cast<bf16*>(ptr); ptr += ik_b;
                    if (pos > 0) {
                        CK(cudaMemcpy(d.kc, h_k.data() + di * (size_t)pos * kv_rb, (size_t)pos * kv_rb, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(d.vc, h_v.data() + di * (size_t)pos * kv_rb, (size_t)pos * kv_rb, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(d.ikc, h_ik.data() + di * (size_t)pos * ik_rb, (size_t)pos * ik_rb, cudaMemcpyHostToDevice));
                    }
                    ++di;
                }
                hip_dyn_kv_borrowed = true;
                kv_cap_ctx = new_cap;
                std::fprintf(stderr, "[kv] elastic HIP KV grown to %d tokens (%.2f MiB borrowed in-place, hot slots %d -> %d, 0 VMM churn)\n",
                             kv_cap_ctx, (double)(n_dsa * layer_b) / 1048576.0, before_nhot, tier.nhot_active);
                return;
            }
            std::fprintf(stderr, "[kv] FATAL: elastic HIP KV growth to %d tokens (%.2f MiB) exceeded expert pool capacity\n",
                         new_cap, (double)total_need / 1048576.0);
            std::exit(2);
        }

        // Fallback: plain hipMalloc (e.g. tier.full or forced growth)
        for (auto& l : L) {
            if (l.mixer != 2) continue;
            Dsa& d = l.dsa;
            void *nkc = nullptr, *nvc = nullptr;
            bf16* nikc = nullptr;
            CK(cudaMalloc(&nkc, kc_b));
            CK(cudaMalloc(&nvc, kc_b));
            CK(cudaMalloc(&nikc, ik_b));
            if (pos > 0 && d.kc && d.vc && d.ikc) {
                CK(cudaMemcpyAsync(nkc, d.kc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(nvc, d.vc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(nikc, d.ikc, (size_t)pos * ik_rb, cudaMemcpyDeviceToDevice, st));
                CK(cudaStreamSynchronize(st));
            }
            if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
            if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
            if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
            d.kc = nkc; d.vc = nvc; d.ikc = nikc;
        }
        kv_cap_ctx = new_cap;
        std::fprintf(stderr, "[kv] dynamic HIP KV grown to %d tokens (%.2f MiB hipMalloc fallback)\n",
                     kv_cap_ctx, (double)(n_dsa * layer_b) / 1048576.0);
        return;
    }
    if (!elastic_kv) return;
    // the attention / indexer kernels read whole split-KV tiles past the last valid position (masked): map a margin of rows (4096-row rounding + 8192), never past the reserved range
    const int upto_m = std::min(max_ctx, ((upto + 4095) / 4096) * 4096 + 8192);
    bool need_flush = false;
    for (size_t i = 0; i < ekv.size(); ++i) {
        if (!ekv[i].ensure(std::min((size_t)upto_m * ekv_bpt[i], ekv[i].reserved_bytes()), &need_flush)) { std::fprintf(stderr, "elastic KV: cannot map memory for %d tokens\n", upto_m); std::exit(2); }
    }
    if (need_flush) {
        if (!ncx::ElasticBuf::flush_tlb()) {
            std::fprintf(stderr, "elastic KV: cannot flush GPU TLB after remap for %d tokens\n", upto_m);
            std::exit(2);
        }
        for (auto& b : ekv) b.mark_flushed();
    }
    size_t tot = 0;
    for (auto& b : ekv) tot += b.mapped_bytes();
    if (tot >= ekv_logged + (256u << 20)) {
        ekv_logged = tot;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        std::fprintf(stderr, "[kv] ctx %d: KV mapped %.3f GiB, GPU used %.2f GiB\n", upto, tot / 1073741824.0, (tb - fb) / 1073741824.0);
    }
#else
    (void)upto;
#endif
}

void Engine::kv_trim() {
#if defined(STRATA_USE_HIP)
    if (hip_dyn_kv && (kv_cap_ctx > 8192 || hip_dyn_kv_borrowed)) {
        const double t0 = now_s();
        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (st3) CK(cudaStreamSynchronize(st3));
        if (stc) CK(cudaStreamSynchronize(stc));
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();
        for (auto& l : L) {
            if (l.mixer != 2) continue;
            Dsa& d = l.dsa;
            if (!hip_dyn_kv_borrowed) {
                if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
                if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
                if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
            }
            d.kc = d.kc_init;
            d.vc = d.vc_init;
            d.ikc = d.ikc_init;
        }
        kv_cap_ctx = std::min(max_ctx, 8192);
        if (hip_dyn_kv_borrowed) {
            const int before = tier.nhot_active;
            if (kv_old_nhot > tier.nhot_active) tier.nhot_active = std::min(kv_old_nhot, tier.nhot);
            std::vector<int> r_gs, r_slots;
            r_gs.reserve(kv_ev.size());
            r_slots.reserve(kv_ev.size());
            for (const VisEvict& v : kv_ev) {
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
            const size_t n_restored = r_gs.size();
            kv_ev.clear();
            kv_old_nhot = 0;
            kv_pool_end = 0;
            kv_pool_lo = 0;
            hip_dyn_kv_borrowed = false;
            std::fprintf(stderr, "[kv] elastic HIP KV reset: hot slots %d -> %d (re-seeded %zu experts in %.1f ms)\n",
                         before, tier.nhot_active, n_restored, (now_s() - t0) * 1000.0);
        }
        return;
    }
    if (!elastic_kv) return;
    size_t tot = 0;
    for (auto& b : ekv) tot += b.mapped_bytes();
    for (auto& b : ekv) b.trim(0);
    if (tot) {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        std::fprintf(stderr, "[kv] reset: KV unmapped %.3f GiB, GPU used %.2f GiB\n", tot / 1073741824.0, (tb - fb) / 1073741824.0);
    }
    ekv_logged = 0;
#endif
}

bool Engine::vision_borrow_vram(size_t want_bytes, void** out_ptr, size_t* out_bytes, bool force) {
    if (out_ptr) *out_ptr = nullptr;
    if (out_bytes) *out_bytes = 0;
    if (arch.integrated || want_bytes == 0) return false;
    if (!force && budget_free_vram() >= want_bytes + (192ull << 20)) return false;
    if (tier.full || !tier.d_pool || tier.nhot_active <= 0) return false;
    if (pp_on) pp_end();
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (nxt) nxt_w->run([this] { nxt->reset(); });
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

