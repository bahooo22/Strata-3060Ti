// ncx: ncx_main_prefill.cuh - part 07 of the ncx_main split. pp_end, ensure_stage, fetch_experts_batch, prefill_super/prompt
    pp_on = true;
    pp_lm_on = allow_super && lm_env && (tier.nscratch >= 2);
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
    if (pp_kv_mirror_cells > 0 || pp_kv_ik_cells > 0) {
        std::fprintf(stderr, "[pp-pool] + 1-layer streamed-KV VRAM mirror (%s, %d cells, %.1f MiB)\n",
                     pp_kv_mirror_cells > 0 ? "K+V+idx" : "idx-only",
                     pp_kv_mirror_cells > 0 ? pp_kv_mirror_cells : pp_kv_ik_cells,
                     kv_mir_need / 1048576.0);
    }
    if (pp_idx_tile > 0) {
        std::fprintf(stderr, "[pp-pool] indexer tile %d (%.1f MiB borrowed from arena for pos+n=%zu)\n",
                     pp_idx_tile, (double)idx_need / 1048576.0, max_end);
    }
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
    if (pp_saved_idx_scores != nullptr) {
        d_idx_scores = pp_saved_idx_scores;
        idx_scores_elems = pp_saved_idx_scores_elems;
        pp_saved_idx_scores = nullptr;
        pp_saved_idx_scores_elems = 0;
    }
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
    if (dsa_flt_hits > 0) {
        std::fprintf(stderr, "[pp-pool] filtered 64x64 DSA indexer+topk hits=%llu\n", (unsigned long long)dsa_flt_hits);
    }
    pp_ev.clear();
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (sm120_overlap_on) sm120_overlap_dirty = true;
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

void Engine::fetch_prefill_readahead_gs(const int* gs, const int* slots, int count, cudaStream_t cs) {
    if (count <= 0) return;
    if (!cs) cs = stc;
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
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)j.slot], j.dst, j.bytes, cudaMemcpyHostToDevice, cs));
        CK(cudaEventRecord(tier.stage_ev[j.stage], cs));
        tier.stage_used[j.stage] = true;
        tier.fetch_bytes += j.bytes;
        return true;
    };
    for (int i = 0; i < count && read_ok; ++i) {
        const int g = gs[i], slot = slots[i];
        pp_note_stg_slot(slot);
        const ncx::Expert& x = pack.experts[(size_t)g];
        const TierHome home = source_home(g);
        if (home == HOME_PINNED) { fetch_expert(g, slot, cs); continue; }
        if (outstanding == Tier::NSTAGE && !finish(true)) { read_ok = false; break; }
        if (!ensure_stage()) { fetch_expert(g, slot, cs); continue; }
        const int si = tier.stage_cur;
        tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
        if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));
        PPReadPool::Job& j = jobs[tail];
        tail = (tail + 1) % Tier::NSTAGE;
        j = PPReadPool::Job{};
        j.home = home;
        j.slot = slot;
        j.stage = si;
        j.dst = tier.h_stage + (size_t)si * tier.slot_bytes;
        j.bytes = x.bytes;
        if (home == HOME_PACK) { j.pack = &pack; j.exp = &x; j.off = x.off; ++tier.ssd_reads; }
        else j.src = tier.h_pageable.get() + tier.pageable_off[(size_t)g];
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

void Engine::fetch_experts_batch(const int* gs, const int* slots, int count, cudaStream_t cs) {
    if (count <= 0) return;
    if (!cs) cs = st;
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    std::vector<int> unpin_gs, unpin_slots;
    dsts.reserve((size_t)count);
    srcs.reserve((size_t)count);
    sizes.reserve((size_t)count);
    for (int i = 0; i < count; ++i) {
        const int g = gs[i], slot = slots[i];
        pp_note_stg_slot(slot);
        const ncx::Expert& x = pack.experts[(size_t)g];
        if (const uint8_t* hp = tier.pin_host_ptr(g)) {
            dsts.push_back(tier.d_pool + tier.slot_off[(size_t)slot]);
            srcs.push_back(hp);
            sizes.push_back(x.bytes);
            tier.fetch_bytes += x.bytes;
        } else {
            unpin_gs.push_back(g);
            unpin_slots.push_back(slot);
        }
    }
    if (!dsts.empty()) {
        bool batched = false;
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        static const bool use_batch = !std::getenv("NCX_DMA_BATCH") || std::atoi(std::getenv("NCX_DMA_BATCH")) != 0;
        if (use_batch && dsts.size() > 1) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attr.srcLocHint.type = cudaMemLocationTypeHost;
            attr.dstLocHint.type = cudaMemLocationTypeDevice;
            attr.dstLocHint.id = dev;
            size_t attrIdx = 0;
            cudaError_t be = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attrIdx, 1, cs);
            if (be == cudaSuccess) batched = true;
            else (void)cudaGetLastError();
        }
#endif
        if (!batched) {
            for (size_t i = 0; i < dsts.size(); ++i) {
                CK(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyHostToDevice, cs));
            }
        }
    }
    if (!unpin_gs.empty()) {
        // P15: use 4-worker parallel host read-ahead for unpinned (pageable/PACK) experts in super-batches & pp_end refill.
        if (pp_readahead && unpin_gs.size() > 1) {
            fetch_prefill_readahead_gs(unpin_gs.data(), unpin_slots.data(), (int)unpin_gs.size(), cs);
        } else {
            for (size_t i = 0; i < unpin_gs.size(); ++i) fetch_expert(unpin_gs[i], unpin_slots[i], cs);
        }
    }
}

bool Engine::prefill_super_chunks(const int* ids, const std::vector<SuperChunk>& chunks, bool want_last_logits,
                                  std::vector<std::vector<uint8_t>>* ckpt_blobs,
                                  const std::function<bool(int, int)>& layer_cb) {
    if (chunks.empty()) return true;
    const int S = (int)chunks.size();
    int M_tot = 0;
    for (const auto& ch : chunks) M_tot += ch.len;
    if (pos + M_tot > max_ctx) { std::fprintf(stderr, "prefill_super: pos=%d + M=%d exceeds max_ctx=%d\n", pos, M_tot, max_ctx); std::exit(4); }
    if (kv_elastic) {
        if (!ensure_kv_for(pos + M_tot)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + M_tot); std::exit(5); }
    }
    if (kv_stream_on) ensure_kv_host_for(pos + M_tot);
    kv_ensure(pos + M_tot);

    // Map chunk index -> ckpt_blobs index for borders that request GDP checkpoint capture inside the layer loop.
    std::vector<int> ckpt_slot((size_t)S, -1);
    const size_t gdp_lb = (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4;
    if (ckpt_blobs) {
        int n_ck = 0;
        for (int c = 0; c < S; ++c) if (chunks[(size_t)c].save_ckpt) ckpt_slot[(size_t)c] = n_ck++;
        int n_gdp = 0;
        for (const auto& l : L) if (l.mixer == 1) ++n_gdp;
        ckpt_blobs->resize((size_t)n_ck);
        for (int ci = 0; ci < n_ck; ++ci) (*ckpt_blobs)[(size_t)ci].resize((size_t)n_gdp * gdp_lb);
    }

    // Step 0: embed all S chunks into d_lm_streams (synchronize before reusing pinned h_emb_raw on c > 0)
    for (int c = 0; c < S; ++c) {
        const int off = chunks[(size_t)c].off;
        const int Tc = chunks[(size_t)c].len;
        if (c > 0) CK(cudaStreamSynchronize(st));
        embed_rows(ids + off, Tc);
        nc_embed_to_wide_streams(d_emb, d_lm_streams + (size_t)off * R * H, Tc, H, R, st);
    }
    // Step 1: inter-layer double-buffered staging runner across ALL MoE layers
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
    if (layer_cb && !ev_super_ly[0]) {
        CK(cudaEventCreateWithFlags(&ev_super_ly[0], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_super_ly[1], cudaEventDisableTiming));
    }
    float* const saved_streams = d_streams;
    const int nl = (int)L.size();
    int gdp_idx = 0;
    auto capture_gdp_ckpt = [&](const Layer& l, int c) {
        if (!ckpt_blobs || l.mixer != 1) return;
        const int ci = ckpt_slot[(size_t)c];
        if (ci < 0) return;
        uint8_t* b = (*ckpt_blobs)[(size_t)ci].data() + (size_t)gdp_idx * gdp_lb;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, st));
    };
    auto begin_dsa_mirror = [&](Layer& ly) -> bool {
        dsa_mir_kc = nullptr;
        dsa_mir_vc = nullptr;
        dsa_mir_ikc = nullptr;
        if (ly.mixer != 2 || !kv_stream_on || !ly.dsa.kv_stream.h_kc) return false;
        const int end_cells = pos + M_tot;
        if (!ly.dsa.kv_stream.hot_cache_engaged && end_cells <= ly.dsa.kv_stream.res_cells) return false;
        const bool use_kv = (d_pp_kv_k != nullptr && d_pp_kv_v != nullptr && end_cells <= pp_kv_mirror_cells);
        const bool use_ik = (d_pp_kv_ik != nullptr && end_cells <= pp_kv_ik_cells);
        if (!use_kv && !use_ik) return false;
        if (pos > 0) {
            ly.dsa.kv_stream.copy_host_to_dev(0, pos, use_kv ? d_pp_kv_k : nullptr, use_kv ? d_pp_kv_v : nullptr,
                                              use_ik ? d_pp_kv_ik : nullptr, st,
                                              kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
        }
        dsa_mir_kc = use_kv ? d_pp_kv_k : nullptr;
        dsa_mir_vc = use_kv ? d_pp_kv_v : nullptr;
        dsa_mir_ikc = use_ik ? d_pp_kv_ik : nullptr;
        return true;
    };
    auto end_dsa_mirror = [&](Layer& ly) {
        if (!dsa_mir_kc && !dsa_mir_ikc) return;
        const size_t kv_rb = ly.dsa.kv_stream.kv_rb;
        const uint8_t* src_k = dsa_mir_kc ? (static_cast<const uint8_t*>(dsa_mir_kc) + (size_t)pos * kv_rb) : nullptr;
        const uint8_t* src_v = dsa_mir_vc ? (static_cast<const uint8_t*>(dsa_mir_vc) + (size_t)pos * kv_rb) : nullptr;
        const uint8_t* src_ik = dsa_mir_ikc ? (reinterpret_cast<const uint8_t*>(dsa_mir_ikc) + (size_t)pos * 256u) : nullptr;
        ly.dsa.kv_stream.copy_dev_to_host(pos, M_tot, src_k, src_v, src_ik, st,
                                          kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
        if (!ly.dsa.kv_stream.hot_cache_engaged && pos < ly.dsa.kv_stream.res_cells) {
            const int rT = std::min(M_tot, ly.dsa.kv_stream.res_cells - pos);
            const size_t off_k = (size_t)pos * kv_rb;
            if (src_k) CK(cudaMemcpyAsync(static_cast<uint8_t*>(ly.dsa.kv_stream.d_res_kc) + off_k, src_k, (size_t)rT * kv_rb, cudaMemcpyDeviceToDevice, st));
            if (src_v) CK(cudaMemcpyAsync(static_cast<uint8_t*>(ly.dsa.kv_stream.d_res_vc) + off_k, src_v, (size_t)rT * kv_rb, cudaMemcpyDeviceToDevice, st));
            ly.dsa.kv_stream.prefix_written = std::min(ly.dsa.kv_stream.res_cells, std::max(ly.dsa.kv_stream.prefix_written, pos + M_tot));
        }
        if (const int iT = ly.dsa.kv_stream.idx_rows_to_vram(pos, M_tot); src_ik && iT > 0)
            CK(cudaMemcpyAsync(static_cast<uint8_t*>(ly.dsa.kv_stream.d_res_ikc) + (size_t)pos * 256u, src_ik, (size_t)iT * 256u, cudaMemcpyDeviceToDevice, st));
        dsa_mir_kc = nullptr;
        dsa_mir_vc = nullptr;
        dsa_mir_ikc = nullptr;
    };
    for (int li = 0; li < nl; ++li) {
        if (layer_cb && li >= 2) {
            CK(cudaEventSynchronize(ev_super_ly[(li - 2) & 1]));
            if (!layer_cb(li - 1, nl)) {
                CK(cudaStreamSynchronize(st));
                CK(cudaStreamSynchronize(stc));
                d_streams = saved_streams;
                dsa_mir_kc = dsa_mir_vc = nullptr;
                dsa_mir_ikc = nullptr;
                if (n_stg > 0) pp_super_had_prev = true;
                return false;
            }
        }
        Layer& l = L[(size_t)li];
        if (l.ffn != 2) {
            const bool did_mir = begin_dsa_mirror(l);
            for (int c = 0; c < S; ++c) {
                const int off = chunks[(size_t)c].off;
                const int Tc = chunks[(size_t)c].len;
                d_streams = d_lm_streams + (size_t)off * R * H;
                if (l.mixer) {
                    nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                    if (l.mixer == 1) {
                        run_gdp(l, Tc, true);
                        capture_gdp_ckpt(l, c);
                    } else {
                        run_dsa(l.dsa, pos + off, Tc, true);
                    }
                    qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), Tc, false, l.a_write, l.a_ret, d_mixer, nullptr);
                }
                if (l.ffn == 1) {
                    nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                    qlin(l.d_w1, d_ffn_in, Tc, d_dense_inter);
                    nc_clamped_relu2_inplace(d_dense_inter, (int64_t)Tc * 12288, CLAMP, st);
                    qlin_write(l.d_w2, d_dense_inter, Tc, false, l.f_write, l.f_ret, d_ffn_out, nullptr);
                }
            }
            if (did_mir) end_dsa_mirror(l);
            if (l.mixer == 1) ++gdp_idx;
            if (layer_cb) CK(cudaEventRecord(ev_super_ly[li & 1], st));
            continue;
        }
        // MoE layer: B1 = router + down + mixer for all S chunks in exact sequential order
        const bool did_mir = begin_dsa_mirror(l);
        int peer_sent = 0, peer_done = 0, peer_head = 0, peer_tail = 0, peer_inflight = 0, zacc_ready = 0;
        int peer_tc[2] = {0, 0};
        const int peer_step = peer ? peer->tmax() : 0;
        auto peer_fill = [&](int avail_tokens) {
            if (!peer) return;
            while (peer_inflight < 2 && peer_sent < avail_tokens) {
                const int tc = std::min(peer_step, avail_tokens - peer_sent);
                peer->start_slice(l.moe_slot, tc, d_lm_ids + (size_t)peer_sent * TOPK, d_lm_latent + (size_t)peer_sent * LAT, CLAMP, st, peer_tail);
                peer_tc[peer_tail] = tc;
                peer_sent += tc;
                peer_tail = 1 - peer_tail;
                ++peer_inflight;
            }
        };
        auto peer_drain_one = [&]() {
            if (!peer || peer_inflight == 0) return;
            const int tc = peer_tc[peer_head];
            if (peer_done + tc > zacc_ready) return;
            peer->finish_slice_f64(l.moe_slot, tc, d_lm_ids + (size_t)peer_done * TOPK, d_lm_wts + (size_t)peer_done * TOPK,
                                   d_lm_zacc + (size_t)peer_done * LAT, st, peer_head);
            peer_done += tc;
            peer_head = 1 - peer_head;
            --peer_inflight;
            peer_fill(M_tot);
        };
        for (int c = 0; c < S; ++c) {
            const int off = chunks[(size_t)c].off;
            const int Tc = chunks[(size_t)c].len;
            d_streams = d_lm_streams + (size_t)off * R * H;
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
            bf16_linear(d_shortcut, l.gate, d_router, Tc, NEXP, H);
            nc_moe_router_topk(d_router, l.router_bias, d_lm_ids + (size_t)off * TOPK, d_lm_wts + (size_t)off * TOPK, Tc, NEXP, TOPK, ROUTED_SCALE, true, st);
            if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, Tc, d_lm_latent + (size_t)off * LAT);
            else bf16_linear(d_shortcut, l.down, d_lm_latent + (size_t)off * LAT, Tc, LAT, H);
            // Early B1 dispatch: start GPU1 double-buffered slices while GPU0 runs B1 mixers!
            peer_fill(off + Tc);
            if (l.mixer) {
                nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                if (l.mixer == 1) {
                    run_gdp(l, Tc, true);
                    capture_gdp_ckpt(l, c);
                } else {
                    run_dsa(l.dsa, pos + off, Tc, true);
                }
                qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), Tc, false, l.a_write, l.a_ret, d_mixer, nullptr);
            }
        }
        if (did_mir) end_dsa_mirror(l);
        if (l.mixer == 1) ++gdp_idx;
        pmark("super_mix");
        // B2 = routed experts: resident first, then each off-card staging group ONCE across all S chunks!
#if defined(STRATA_USE_HIP)
        if (pack.iq_experts()) {
            const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
            ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
        }
#endif
        const ncx::ExpDesc* d_tab_res = d_pp_res_tab + (size_t)l.moe_slot * NEXP;
        peer_fill(M_tot);
        for (int c = 0; c < S; ++c) {
            const int off = chunks[(size_t)c].off;
            const int Tc = chunks[(size_t)c].len;
            ncx::launch_expert_prep(d_lm_latent + (size_t)off * LAT, Tc, xs, st);
            ncx::set_expert_rows(Tc);
            ncx::launch_expert_pairs(d_tab_res, d_lm_ids + (size_t)off * TOPK, nullptr, Tc * TOPK, TOPK, CLAMP, d_e8p, xs, st);
            ncx::launch_expert_combine_accum_f64(d_tab_res, d_lm_ids + (size_t)off * TOPK, xs.y, d_lm_wts + (size_t)off * TOPK,
                                                 Tc, TOPK, d_lm_zacc + (size_t)off * LAT, true, st);
            zacc_ready = off + Tc;
            peer_drain_one();
            peer_drain_one();
        }
        pmark("super_res");
#if defined(STRATA_USE_HIP)
        if (next_stg == 0) { issue_stg(); issue_stg(); }
#endif
        const int g0 = pp_layer_g0[(size_t)l.moe_slot];
        const int gn = pp_layer_gn[(size_t)l.moe_slot];
        size_t off_cnt = 0;
        for (int gi = g0; gi < g0 + gn; ++gi) {
            const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
            off_cnt += grp.gs.size();
            while (next_stg <= gi) issue_stg();
            const int h = grp.half;
            CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
            const ncx::ExpDesc* d_tab_g = d_pp_stg_tabs + (size_t)gi * NEXP;
#if !defined(STRATA_USE_HIP)
            if (d_pp_r4_stg && d_pp_r4_tabs && S >= 2 && grp.gs.size() <= pp_r4_cap_slots) {
                constexpr size_t R4_MAT_B = (size_t)(IDIM * LAT / 256) * 144u;
                constexpr size_t R4_SLAB_B = 2u * R4_MAT_B;
                for (size_t j = 0; j < grp.gs.size(); ++j) {
                    const int g = grp.gs[j];
                    const ncx::ExpDesc& dm = h_tab_meta[(size_t)g];
                    const uint8_t rc1 = ncx::r4_code_for(dm.c1);
                    const uint8_t rc2 = ncx::r4_code_for(dm.c2);
                    if (!rc1 && !rc2) continue;
                    const uint8_t* src = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
                    uint8_t* dst = d_pp_r4_stg + j * R4_SLAB_B;
                    if (rc1) ncx::launch_repack_iq_to_r4(dm.c1, src, dst, (int64_t)(IDIM * LAT / 256), st);
                    else CK(cudaMemcpyAsync(dst, src, dm.w2off, cudaMemcpyDeviceToDevice, st));
                    if (rc2) ncx::launch_repack_iq_to_r4(dm.c2, src + dm.w2off, dst + R4_MAT_B, (int64_t)(IDIM * LAT / 256), st);
                    else CK(cudaMemcpyAsync(dst + R4_MAT_B, src + dm.w2off, pack.experts[(size_t)g].bytes - dm.w2off, cudaMemcpyDeviceToDevice, st));
                }
                d_tab_g = d_pp_r4_tabs + (size_t)gi * NEXP;
            }
#endif
            for (int c = 0; c < S; ++c) {
                const int off = chunks[(size_t)c].off;
                const int Tc = chunks[(size_t)c].len;
                ncx::launch_expert_prep(d_lm_latent + (size_t)off * LAT, Tc, xs, st);
                ncx::set_expert_rows(Tc);
                ncx::launch_expert_pairs(d_tab_g, d_lm_ids + (size_t)off * TOPK, nullptr, Tc * TOPK, TOPK, CLAMP, d_e8p, xs, st);
                ncx::launch_expert_combine_accum_f64(d_tab_g, d_lm_ids + (size_t)off * TOPK, xs.y, d_lm_wts + (size_t)off * TOPK,
                                                     Tc, TOPK, d_lm_zacc + (size_t)off * LAT, false, st);
                peer_drain_one();
                peer_drain_one();
            }
            CK(cudaEventRecord(ev_comp[h], st));
            issue_stg();  // inter-layer prefetch: immediately queues gi+2 (next group of this layer or layer l+1)
        }
        while (peer_inflight > 0) peer_drain_one();
        if ((size_t)NEXP > off_cnt) tier.hits += (size_t)NEXP - off_cnt;
        pmark("super_stg");
        // B3 = up projection + shared expert + wide write for all S chunks
        for (int c = 0; c < S; ++c) {
            const int off = chunks[(size_t)c].off;
            const int Tc = chunks[(size_t)c].len;
            d_streams = d_lm_streams + (size_t)off * R * H;
            ncx::launch_f64_to_bf16(d_lm_zacc + (size_t)off * LAT, d_zroute, (size_t)Tc * LAT, st);
            nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, Tc, LAT, EPS, st);
            if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, Tc, d_routed_out);
            else bf16_linear(d_znorm, l.up, d_routed_out, Tc, H, LAT);
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.sh_w1, d_ffn_in, Tc, d_shared_inter);
            qlin_act(l.sh_w2, d_shared_inter, Tc, d_shared_out);
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, Tc, H, R, st, pack.is_gguf);
        }
        pmark("super_out");
        if (layer_cb) CK(cudaEventRecord(ev_super_ly[li & 1], st));
    }
    d_streams = saved_streams;
    if (want_last_logits) {
        const SuperChunk& last_c = chunks.back();
        nc_wide_read_rmsnorm(d_lm_streams + (size_t)last_c.off * R * H, readout, final_norm, d_final_h, last_c.len, H, R, EPS, st, pack.is_gguf, nullptr);
        logits(last_c.len - 1, 1);
    }
    pos += M_tot;
    if (n_stg > 0) pp_super_had_prev = true;
    CK(cudaGetLastError());
    return true;
}

void Engine::prefill_super(const int* ids, int M_tot, bool want_last_logits) {
    const int C = pp_T;
    std::vector<SuperChunk> chunks;
    for (int off = 0; off < M_tot; off += C) {
        chunks.push_back(SuperChunk{off, std::min(C, M_tot - off), false});
    }
    (void)prefill_super_chunks(ids, chunks, want_last_logits, nullptr, nullptr);
}

void Engine::prefill_prompt(const int* ids, int n_tokens, int tmax, bool want_last_logits) {
    tmax = ncx::clamp_prefill_tmax(tmax, Tmax);
    if (kv_stream_on) ensure_kv_host_for(pos + n_tokens);
    const int ppc = pp_begin(n_tokens, tmax, /*allow_super=*/true);
    if (pp_on && pp_lm_on) {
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

__global__ void k_expert_h2d(uint4* dst, const uint4* src, uint32_t n) {
    const uint32_t base = (uint32_t)blockIdx.x * 1024u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = base + (uint32_t)threadIdx.x + 256u * (uint32_t)i;
        if (idx < n) dst[idx] = src[idx];
    }
}

void Engine::expert_h2d(int slot, const uint8_t* src, uint32_t bytes, cudaStream_t cs, const uint8_t* d_src) {
    uint8_t* dst = tier.d_pool + tier.slot_off[(size_t)slot];
    if (kcopy && (bytes & 15u) == 0u) {
        const uint8_t* dev_ptr = d_src;
        if (!dev_ptr && tier.h_stage && src >= tier.h_stage && src < tier.h_stage + Tier::NSTAGE * tier.slot_bytes) {
            if (!d_stage_base) {
                void* p = nullptr;
                if (cudaHostGetDevicePointer(&p, (void*)tier.h_stage, 0) == cudaSuccess) d_stage_base = (const uint8_t*)p;
                else (void)cudaGetLastError();
            }
            if (d_stage_base) dev_ptr = d_stage_base + (size_t)(src - tier.h_stage);
        }
        if (dev_ptr && (reinterpret_cast<uintptr_t>(dev_ptr) & 15u) == 0u) {
            const uint32_t n = bytes >> 4;
            const uint32_t blocks = (n + 1023u) / 1024u;
            k_expert_h2d<<<blocks, 256, 0, cs>>>((uint4*)dst, (const uint4*)dev_ptr, n);
            CK(cudaGetLastError());
            return;
        }
    }
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs));
}

void Engine::fetch_expert(int g, int slot, cudaStream_t cs) {
    if (!cs) cs = st;
    pp_note_stg_slot(slot);
    const ncx::Expert& x = pack.experts[(size_t)g];
    const TierHome home = source_home(g);
    if (home == HOME_PINNED) {
        // Pinned homes keep the original direct asynchronous H2D path.
        const uint8_t* src = tier.pin_host_ptr(g);
        const uint8_t* d_src = tier.pin_dev_ptr(g);
        expert_h2d(slot, src, x.bytes, cs, d_src);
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
            const uint8_t* src = home == HOME_PAGEABLE ? tier.h_pageable.get() + tier.pageable_off[(size_t)g]
                                                       : pack.at(x.off);
            CK(cudaMemcpy(tier.d_pool + tier.slot_off[(size_t)slot], src, x.bytes, cudaMemcpyHostToDevice));
        }
        tier.fetch_bytes += x.bytes;
        return;
    }
    const int si = tier.stage_cur;
    tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
    if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));  // the previous H2D must finish before this pinned slot is overwritten
    uint8_t* hb = tier.h_stage + (size_t)si * tier.slot_bytes;
    if (home == HOME_PAGEABLE) std::memcpy(hb, tier.h_pageable.get() + tier.pageable_off[(size_t)g], x.bytes);
    else if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
    expert_h2d(slot, hb, x.bytes, cs);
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
        else j.src = tier.h_pageable.get() + tier.pageable_off[(size_t)g];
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
    static const bool fast_lru = !std::getenv("NCX_FAST_LRU") || std::atoi(std::getenv("NCX_FAST_LRU")) != 0;
    if (fast_lru && hot_region && vlru.ready && vlru.nhot_cap == tier.nhot_active) {
        // P22: O(1) bucketed LRU scan across <=28 layer bucket heads per matching size class (exact same victim as linear scan).
        auto scan_fast = [&](bool skip_homeless) -> int {
            int best = -1, best_any = -1;
            double ba = -1.0, ba_any = -1.0;
            for (size_t ci = 0; ci < vlru.caps.size(); ++ci) {
                const uint32_t cap = vlru.caps[ci];
                if (cap < need) continue;
                const bool exact = (cap == need);
                if (!exact && best >= 0) break;  // exact size class already found a victim
                // Check free bucket first (age = 1e30, always wins)
                for (int s = vlru.head[ci * VictimLru::STRIDE + VictimLru::FREE_BUCKET]; s >= 0; s = vlru.next[(size_t)s]) {
                    if (protect[(size_t)s]) continue;
                    if ((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
                    if (exact) return s;
                    if (1e30 > ba_any) { ba_any = 1e30; best_any = s; }
                    break;
                }
                for (int lb = 0; lb < VictimLru::MAX_LAYERS; ++lb) {
                    const int b = (int)ci * VictimLru::STRIDE + lb;
                    int s = vlru.head[(size_t)b];
                    while (s >= 0) {
                        if (!protect[(size_t)s] &&
                            !((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen)) {
                            const int g = tier.slot_g[(size_t)s];
                            if (!(skip_homeless && g >= 0 && source_home(g) == HOME_PACK)) break;
                        }
                        s = vlru.next[(size_t)s];
                    }
                    if (s < 0) continue;
                    const uint64_t lu = tier.last[(size_t)s];
                    const double raw_age = (tier.clock > lu) ? (double)(tier.clock - lu) : 0.0;
                    const double age = raw_age * (double)layer_slot_inv_weight(lb);
                    if (exact) { if (age > ba || (age == ba && (best < 0 || s < best))) { ba = age; best = s; } }
                    else { if (age > ba_any || (age == ba_any && (best_any < 0 || s < best_any))) { ba_any = age; best_any = s; } }
                }
            }
            return best >= 0 ? best : best_any;
        };
        if (keep_homeless) {
            const int v = scan_fast(true);
            if (v >= 0) return v;
        }
        return scan_fast(false);
    }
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
        vlru.touch(s, g);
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
    if (pack.iq_experts()) {
        const auto& dm = h_tab_meta[(size_t)base_g];
        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(base_g / NEXP));
    }
#endif
    ncx::set_expert_rows(T);
    ncx::launch_expert_pairs(d_tab, d_topk_ids, d_pairs, npairs, TOPK, CLAMP, d_e8p, xs, st);
}

#if defined(STRATA_USE_HIP)
// Load-time timing for the CPU-expert policy: median seconds to copy n pinned experts of one MoE layer into scratch slots and run
// them on the GPU for one decode row, as a miss does. Returns 0 if the layer has fewer than n pinned experts.
double Engine::time_miss_copy_path(int layer, int n) {
    const int base_g = layer * NEXP;
    std::vector<int> es;
    for (int e = 0; e < NEXP && (int)es.size() < n; ++e)
        if (tier.pin_host_ptr(base_g + e) != nullptr && pack.experts[(size_t)(base_g + e)].bytes > 0) es.push_back(e);
    if ((int)es.size() < n || n > tier.nscratch || n > TOPK) return 0;
    std::vector<std::vector<int>> by_e((size_t)NEXP);
    std::vector<int32_t> ids((size_t)TOPK, 0);
    std::vector<uint16_t> z((size_t)LAT);
    for (int i = 0; i < LAT; ++i) z[(size_t)i] = f2bf(0.01f * (float)(i % 37 - 18));
    for (int k = 0; k < n; ++k) {
        ids[(size_t)k] = es[(size_t)k];
        by_e[(size_t)es[(size_t)k]].push_back(k);
        tier.res[(size_t)(base_g + es[(size_t)k])] = tier.nhot + k;
    }
    CK(cudaMemcpy(d_topk_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_latent, z.data(), z.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    ncx::launch_expert_prep(d_latent, 1, xs, st);
    std::vector<double> ts;
    for (int rep = 0; rep < 24; ++rep) {
        CK(cudaStreamSynchronize(st));
        const double t0 = now_s();
        for (int k = 0; k < n; ++k) fetch_expert(base_g + es[(size_t)k], tier.nhot + k, stc);
        CK(cudaEventRecord(ev_copy, stc));
        CK(cudaStreamWaitEvent(st, ev_copy, 0));
        pool_group(es, by_e, base_g, 1);
        CK(cudaStreamSynchronize(st));
        if (rep >= 8) ts.push_back(now_s() - t0);
    }
    for (int e : es) tier.res[(size_t)(base_g + e)] = -1;
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}
#endif

void Engine::run_moe_pool(Layer& l, int T, int phase) {
    if (phase == 2) {  // finish of a decode step whose copies were issued by phase 3: wait for them, run the experts, collect the CPU experts, combine
        if (!pp.grp.empty() && !(kcopy_opt && !cpool)) CK(cudaStreamWaitEvent(st, ev_copy, 0));
        if (!pp.res_list.empty() || !pp.grp.empty()) {
            std::vector<int> all(pp.res_list);
            all.insert(all.end(), pp.grp.begin(), pp.grp.end());
            pool_group(all, pp.by_e, pp.base_g, T);
            pp.res_list.clear();
        }
