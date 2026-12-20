// ncx: ncx_main_part04.cuh - part 04 of the ncx_main split
        if (use_cpu && ++tier.miss_heat[(size_t)(base_g + e)] < cpu_admit) cpu_list.push_back(e);
        else { missing.push_back(e); if (use_cpu) tier.miss_heat[(size_t)(base_g + e)] = 0; }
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
        for (int n = 0; pf_next < missing.size() && n < pf_half; ++n) {
            const int e = missing[pf_next++];
            const int g = base_g + e;
            const int s = pf_sbase + h * pf_half + n;
            static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;  // timing probe only (wrong tokens): the prefill expert uploads are skipped = the compute-only bound
            if (!nocopy) fetch_expert(g, s, stc);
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
        for (int e : resident) { tier.last[(size_t)tier.res[(size_t)(base_g + e)]] = tier.clock++; ++tier.hits; }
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
            const uint8_t* slab = tier.pin_off[(size_t)g] >= 0 ? tier.h_pin + tier.pin_off[(size_t)g] : pack.map + x.off;
            if (tier.pin_off[(size_t)g] < 0) ++tier.ssd_reads;
            for (int p : by_e[(size_t)e]) {
                ncx::NcxCpuExpertJob j;
                j.slab = slab;
                j.w2off = h_tab_meta[(size_t)g].w2off;
                j.c1 = h_tab_meta[(size_t)g].c1;
                j.c2 = h_tab_meta[(size_t)g].c2;
                j.flags = h_tab_meta[(size_t)g].flags;
                j.z = h_zf.data() + (size_t)(p / TOPK) * LAT;
                j.zh = nullptr;
                j.y = ((cpu_mapped && T <= 6) ? h_ycpu_m : h_ycpu.data()) + cjobs.size() * LAT;
                cjobs.push_back(j);
                cpair.push_back(p);
            }
            ++tier.cpu_expert_calls;
        }
        cpool->submit(cjobs.data(), (int)cjobs.size());
    }
    if (phase == 3 && decode_like) {
        // decode with copy overlap: the missed experts are admitted into the hot region now and copied on the copy stream while the
        // mixer and the shared expert of this layer run; phase 2 launches them. Slots of the resident experts are protected (their
        // kernels are already queued on the compute stream and run concurrently with the copies).
        std::vector<char> protect((size_t)tier.nslots, 0);
        for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        pp.grp.clear();
        pp.tmp_scratch.clear();
        if (pool_heat) {  // decayed use counts: halve every 256 rows, +1 per use
            heat_rows += T;
            if (heat_rows >= 256) { for (float& h : tier.heat) h *= 0.5f; heat_rows = 0; }
            for (int e : resident) tier.heat[(size_t)(base_g + e)] += 1.f;
        }
        for (int e : missing) {
            const int g = base_g + e;
            const int s = pick_victim(protect, true, pack.experts[(size_t)g].bytes);
            if (s < 0) { std::fprintf(stderr, "expert pool deadlock (overlap)\n"); std::exit(7); }
            if (pool_heat) {
                tier.heat[(size_t)g] += 1.f;
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (gv >= 0 && tier.heat[(size_t)g] <= tier.heat[(size_t)gv] && ss < tier.nslots) {
                    // colder than the LRU victim: computed from a scratch slot, the pool keeps its experts
                    fetch_expert(g, ss, stc);
                    tier.res[(size_t)g] = ss;
                    tier.slot_g[(size_t)ss] = g;
                    pp.tmp_scratch.push_back(ss);
                    ++tier.misses;
                    pp.grp.push_back(e);
                    continue;
                }
            }
            protect[(size_t)s] = 1;
            if (tier.slot_g[(size_t)s] >= 0) tier.res[(size_t)tier.slot_g[(size_t)s]] = -1;
            fetch_expert(g, s, stc);
            tier.res[(size_t)g] = s;
            tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            ++tier.misses;
            pp.grp.push_back(e);
        }
        if (!pp.grp.empty()) CK(cudaEventRecord(ev_copy, stc));
        tab_flush(l.moe_slot);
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
    // missing experts: decode steps admit them into the hot region (LRU), prefill batches use the scratch region
    size_t i = 0;
    while (i < missing.size()) {
        std::vector<int> grp;
        std::vector<char> protect((size_t)tier.nslots, 0);
        const bool hot = decode_like;
        // sp-moe: with the early launch the resident experts already run on `st`; the miss copies go to the copy stream NOW (the copy engine at full rate beside the resident kernels and the
        // mixer) and the miss kernels wait for them by event. The slots of this layer's resident experts are protected (their kernels read them concurrently).
        const bool cc = hot && pp.early && miss_stc;
        if (cc) for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        const int cap = hot ? tier.nhot : tier.nscratch;
        while (i < missing.size() && (int)grp.size() < cap) {
            const int e = missing[i++];
            const int g = base_g + e;
            int s = pick_victim(protect, hot, pack.experts[(size_t)g].bytes);
            if (s < 0) { --i; break; }
            protect[(size_t)s] = 1;
            if (tier.slot_g[(size_t)s] >= 0) tier.res[(size_t)tier.slot_g[(size_t)s]] = -1;
            fetch_expert(g, s, cc ? stc : st);
            tier.res[(size_t)g] = s;
            if (hot) tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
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
    if (!cjobs.empty()) {
        cpool->wait();
        if (cpu_mapped && T <= 6) {
            std::memcpy(h_cpidx_m, cpair.data(), cpair.size() * 4);
            ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)cjobs.size(), xs.y, st);
        } else {
            CK(cudaMemcpyAsync(d_ycpu, h_ycpu.data(), cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
            copy_cpidx(cpair);
            ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)cjobs.size(), xs.y, st);
        }
    }
    if (decode_like) tab_flush(l.moe_slot);
    if (phase == 5) {
        pp.redo = !cjobs.empty() || !missing.empty();
        if (!pp.redo) return;  // nothing missed: the combine queued in phase 4 is the result
    }
    ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
}

void Engine::reset() {
    pos = 0;
    for (auto& l : L) {
        if (l.mixer == 1) {
            CK(cudaMemsetAsync(l.gdp.q_conv, 0, (size_t)DQ * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.k_conv, 0, (size_t)DK * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.v_conv, 0, (size_t)DV * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.ssm, 0, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, st));
        }
    }
    CK(cudaStreamSynchronize(st));
    kv_trim();
    if (kv_elastic) {  // the context is empty again: give the KV memory back
        const size_t before = kv_arena.mapped_bytes();
        kv_arena.shrink(0);
        kv_logged = 0;
        if (before > 0) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] reset: unmapped %.3f GiB (mapped now %.3f GiB); device used %.2f GiB\n", before / 1073741824.0,
                         kv_arena.mapped_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
        }
    }
}

void Engine::run_gdp(Layer& l, int T, bool skip_wo) {
    Gdp& g = l.gdp;
    pmark("g_pre");
    qlin(g.w_in, d_normed, T, d_gdp_fused);
    pmark("g_in");
    const bf16 *pq = d_gdp_q, *pk = d_gdp_k, *pv = d_gdp_v, *pg = d_gdp_gate, *pd = d_gdp_decay, *pb = d_gdp_beta;
    if (T == 1) {
        pq = d_gdp_fused;
        pk = pq + DQ;
        pv = pk + DK;
        pg = pv + DV;
        pd = pg + DG;
        pb = pd + DD;
    } else {
        nc_split_6_bf16(d_gdp_fused, d_gdp_q, DQ, d_gdp_k, DK, d_gdp_v, DV, d_gdp_gate, DG, d_gdp_decay, DD, d_gdp_beta, DB, T, st);
    }
    const bool rec = record_hist && T <= HIST_SLOTS && g.ssm_hist != nullptr;
#if !defined(STRATA_USE_HIP)
    // sp-mega: conv + recurrence + o-norm of a decode token in one launch (bit-identical; NCX_GDP_FUSE=0 = the three launches)
    static const bool gdp_fuse = !std::getenv("NCX_GDP_FUSE") || std::atoi(std::getenv("NCX_GDP_FUSE")) != 0;
    if (gdp_fuse && T == 1 && !rec && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)g.ssm & 15u) == 0u) &&
        (((uintptr_t)pq | (uintptr_t)pk | (uintptr_t)pv | (uintptr_t)pg | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        nc_gdp_t1_fused(pq, g.q_conv, g.conv_w, pk, g.k_conv, g.conv_w + (size_t)DQ * 4, pv, g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, pd, pb, g.A_log,
                        g.dt_bias, g.ssm, pg, g.o_norm, d_gdp_onorm, GDP_HEADS, -1e30f, EPS, st);
        pmark("g_fused");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    nc_gdp_conv1d_silu_qkv(pq, d_gdp_qc, g.q_conv, g.conv_w, DQ, pk, d_gdp_kc, g.k_conv, g.conv_w + (size_t)DQ * 4, DK, pv, d_gdp_vc,
                           g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, DV, T, st, rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr,
                           rec ? g.v_hist : nullptr);
    pmark("g_conv");
    static const bool no_wy = std::getenv("NCX_NO_WY") != nullptr;  // nc-fastmtp: deterministic prefill for the identity tests
    const bool use_wy = (T >= 32) && !rec && !no_wy && acfg.gdp_wy;
    if (!use_wy || !nc_gdp_wy_prefill(cb, d_gdp_wy, gdp_wy_bytes, d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, g.ssm,
                                      d_gdp_o, T, GDP_HEADS, -1e30f, st, false, false)) {
        nc_gdp_recurrence(d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, g.ssm, d_gdp_o, T, GDP_HEADS, GDP_QK, GDP_V, GDP_HH,
                          -1e30f, st, rec ? g.ssm_hist : nullptr, false, false);
    }
    pmark("g_rec");
    nc_gdp_o_norm_gated(d_gdp_o, pg, g.o_norm, d_gdp_onorm, T, GDP_HEADS, GDP_V, EPS, st);
    pmark("g_onorm");
    if (skip_wo) return;
    qlin(g.wo, d_gdp_onorm, T, d_mixer);
}

void Engine::run_dsa(Dsa& d, int p0, int T, bool skip_wo) {
    qlin(d.wq, d_normed, T, d_dsa_q);
    nc_bf16_linear(cb, d_normed, d.wk, d_dsa_k, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.wv, d_dsa_v, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H, st);
    nc_kv_cache_append(d_dsa_k, d_dsa_v, d.kc, d.vc, p0, T, ATT_HD, st, NcKvType::BF16);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    nc_idx_k_cache_append(d_idx_kn, d.ikc, p0, T, IDX_HD, st);
    const int32_t* sparse = nullptr;
    if (p0 + T > DSA_TOPK) {
        nc_bf16_linear(cb, d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H, st);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        nc_bf16_linear(cb, d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H, st);
        const bool det_topk = (p0 + T <= 8192);  // nc-fastmtp: tie-stable ordered selection (see k_topk_det); longer contexts keep the library selection + a sort
        for (int t0 = 0; t0 < T; t0 += IDX_TILE) {
            const int tc = std::min(IDX_TILE, T - t0);
            nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, d.ikc, d_idx_scores,
                                d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                nc_device_sm_version(0) >= 80, det_topk);  // sm_80+ tensor-core indexer (the PR engine passes sm_version >= 80)
            if (det_topk) ncx::launch_topk_det(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
        }
        if (!det_topk) ncx::launch_sort_topk_rows(d_idx_topk, T, DSA_TOPK, st);  // nc-fastmtp: a fixed key order, so the bits do not depend on thread timing or the window
        sparse = d_idx_topk;
    }
    if (sub_cb) { sub_cb("dsa_q", d_dsa_q, (size_t)T * ATT_HEADS * ATT_HD * 2); sub_cb("idx_scoresW", d_idx_w, (size_t)T * IDX_HEADS * 2); if (sparse) { sub_cb("idx_topk", d_idx_topk, (size_t)T * DSA_TOPK * 4); } }
    nc_mqa_attention(d_dsa_q, d.kc, d.vc, sparse, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, p0, T, ATT_HEADS, ATT_HD, st, nullptr,
                     NcKvType::BF16, nc_device_sm_version(0) >= 80);  // tiled cp.async+mma MQA prefill is sm_80+ only
    if (sub_cb) sub_cb("dsa_o", d_dsa_o, (size_t)T * ATT_HEADS * ATT_HD * 2);
    if (skip_wo) return;
    qlin(d.wo, d_dsa_o, T, d_mixer);
}

void Engine::forward(const int* ids, int T) {
    if (pp_on && T <= 8) pp_end();  // decode steps / verify windows run on the captured graphs of the small scratch
    if (T > (pp_on ? Tcap : Tmax) || pos + T > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits\n", T, pos); std::exit(4); }
    const double th_fwd0 = now_s();
    static const bool fwd_time = std::getenv("NCX_FWD_TIME") != nullptr;
    static cudaEvent_t ea = nullptr, eb = nullptr;
    if (fwd_time && T == 1) { if (!ea) { cudaEventCreate(&ea); cudaEventCreate(&eb); } cudaEventRecord(ea, st); }
    if (kv_elastic) {
        if (!kv_arena.ensure((size_t)(pos + T))) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + T); std::exit(5); }
        const size_t m = kv_arena.mapped_bytes();
        if (m >= kv_logged + (128ull << 20) || (kv_logged == 0 && m > 0)) {  // one line per 128 MiB of growth
            kv_logged = m;
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] pos %d: mapped %.3f GiB of %.2f GiB reserved; device used %.2f GiB\n", pos + T, m / 1073741824.0,
                         kv_arena.reserved_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
        }
    }
    pmark("start");
    kv_ensure(pos + T);
    if (peer) peer->begin_token(T, CLAMP);  // direct mode: the peer card runs the whole step as one graph, handshakes by mailbox
    embed_rows(ids, T);
    nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    int bi = 0;
    static const int dbgp = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes: 4 = no GDP layers, 8 = no shared experts, 16 = no router/down/up of the routed branch
    bool rd_wait = false;
    auto mixer_body = [&](Layer& l) {
        if ((dbgp & 4) && l.mixer == 1) return;
        nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, false, nullptr);
        if (l.mixer == 1) run_gdp(l, T, true);
        else run_dsa(l.dsa, pos, T, true);
        if (rd_wait) CK(cudaStreamWaitEvent(st, ev_rd, 0));  // the routed branch has finished reading the streams
        qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), T, false, l.a_write, l.a_ret, d_mixer, nullptr);
        pmark(l.mixer == 1 ? "mixer_gdp" : "mixer_dsa");
        if (sub_cb) { sub_cb("normed", d_normed, (size_t)T * H * 2); sub_cb("mixer", d_mixer, (size_t)T * H * 2); }
    };
    // sp-mega: the shared expert depends on the mixer only (it reads the POST-mixer stream); the routed output joins it in the final write.
    // With the mixer on the second stream, the shared expert chain runs there right behind it and beside the routed branch; the write
    // (routed + shared, the same nc_wide_write call the unfused qlin_write makes) follows the join. NCX_SH_EARLY=0 turns it off.
    static const bool sh_early_on = std::getenv("NCX_SH_EARLY") ? std::atoi(std::getenv("NCX_SH_EARLY")) != 0 : NCX_MEGA_DEFAULT;
    bool sh_early_done = false;
    static const bool down_par_on = std::getenv("NCX_DOWN_PAR") ? std::atoi(std::getenv("NCX_DOWN_PAR")) != 0 : NCX_MEGA_DEFAULT;
    auto shared_early = [&](Layer& l) {
        if (!sh_early_on || fuse_decode_ok(T) || (dbgp & 8)) return;
        nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
        qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
        qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out);
        sh_early_done = true;
    };
    static const bool ht_on = std::getenv("NCX_HT") != nullptr;
    static double ht_acc[8] = {};
    static long ht_cnt = 0;
    double ht_t[8] = {};
    auto hts = [&](int i) { if (ht_on && T == 1) ht_t[i] = now_s(); };
    auto tl = [&](const Layer& l, int i) {
        if (!tl_on || T != 1) return;
        const size_t li = (size_t)(&l - L.data());
        if (tl_ev.empty()) { tl_ev.resize(L.size() * 4); for (auto& e : tl_ev) CK(cudaEventCreate(&e)); tl_rec.assign(L.size(), 0); }
        CK(cudaEventRecord(tl_ev[li * 4 + (size_t)i], st));
        tl_rec[li] = 1;
    };
    auto moe_tail = [&](Layer& l, bool fr_) {
        if (fr_) nc_rmsnorm_up_fused(d_zroute, ones768, l.up, d_routed_out, H, EPS, st);
        else if (!(dbgp & 16)) {
            nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
            nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
        }
    };
    auto run_layer = [&](Layer& l) {
        hts(0);
        sh_early_done = false;
        // nc-fastmtp: the routed experts read the PRE-mixer residual (ShortcutMoE), so a decode window runs the mixer on a second stream
        // beside the router / host id round trip / experts / up projection (BW-big entry of the arch table; NCX_OVERLAP=0 turns it off)
        const bool ov = l.ffn == 2 && l.mixer && acfg.shortcut_overlap && st2 && T <= 8 && !prof && !sub_cb && !peer && (!tier.full || overlap_in_graphs);
        const bool defer_pool = l.ffn == 2 && !tier.full && pool_overlap && !ov && (T <= 8 || (pp_defer && pp_cls_ok("NCX_PP_DEFER") && (std::getenv("NCX_PP_DEFER") || (double)arch.vram_bytes >= 10.5 * 1073741824.0))) && taps_dir.empty() && !sub_cb && !peer;
        const bool spec_tail = spec_on && ov && !tier.full && early_on && d_tab_all && !pool_heat && taps_dir.empty();
        // sp-trunk: L2 warm-up of the next layer's weights on a side stream (decode only), joined at the end of this layer
        const bool pfw = use_pf && T == 1 && !prof && !sub_cb && !peer;
        if (pfw) {
            CK(cudaEventRecord(ev_pf, st));
            CK(cudaStreamWaitEvent(stp, ev_pf, 0));
            const size_t li = (size_t)(&l - L.data());
            const int pfm = pf_mode;  // mode 3 / 0.22 blocks per SM in both memory modes (pool proxy, PRO 6000 at a 30 GiB cap: b32 195.2, b37 204.0, b41 203.7, b48 198.0, mode 2 b48 198.2, PF off 182.5)
            const int pfb = pf_blocks;
            // pf_mode bits: 1 = this layer's shared expert (needed after the mixer + routed chains, ~100 us from now, while the DRAM is idle),
            // 2 = the next GDP layer's input matrix + scales, 4 = the first 96 MiB of the LM head from the last layer, 16 = every range of the next layer
            // sp-mega: with the shared expert running right behind the mixer (NCX_SH_EARLY) the layer-start warm-up of its weights (bit 1) hurts: the DRAM is busy with the w_in GEMV and the routed experts (PRO 6000: all steps on 201.5 tok/s with mode 3, 233.5 with mode 2)
            const bool sh_will_early = sh_early_on && ov && !fuse_decode_ok(T);
            if ((pfm & 1) && l.ffn == 2 && !sh_will_early) {
                ncx::launch_l2_prefetch(l.sh_w1.q, (size_t)l.sh_w1.N * l.sh_w1.K, d_pf_sink, pfb, stp);
                ncx::launch_l2_prefetch(l.sh_w2.q, (size_t)l.sh_w2.N * l.sh_w2.K, d_pf_sink, pfb, stp);
            }
            if ((pfm & 2) && li + 1 < L.size() && L[li + 1].mixer == 1) {
                ncx::launch_l2_prefetch(L[li + 1].gdp.w_in.q, (size_t)L[li + 1].gdp.w_in.N * L[li + 1].gdp.w_in.K, d_pf_sink, pfb, stp);
                ncx::launch_l2_prefetch(L[li + 1].gdp.w_in.sc, (size_t)L[li + 1].gdp.w_in.N * L[li + 1].gdp.w_in.K / 64 * 4, d_pf_sink, pfb, stp);
            }
            if ((pfm & 4) && li + 1 == L.size() && lm_head.q) ncx::launch_l2_prefetch(lm_head.q, (size_t)96 << 20, d_pf_sink, pfb, stp);
            if ((pfm & 8) && li + 1 < L.size())  // the small matrices of the next layer (wo, router gate, down, up: < 8 MiB each)
                for (auto& r : L[li + 1].pf) if (r.second < ((size_t)8 << 20)) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            if ((pfm & 16) && li + 1 < L.size())
                for (auto& r : L[li + 1].pf) if (r.second >= pf_min) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            CK(cudaEventRecord(ev_pfj, stp));
        }
        // shortcut-MoE routed branch reads the PRE-mixer residual
        bool fr = false, dpar = false;
        if (l.ffn == 2) {
            pmark("pre");
            fr = fuse_decode_ok(T) && !(dbgp & 16);
            if (fr) {  // wide read + norm + router GEMV + down GEMV in one launch (T == 1)
                if (ov) { CK(cudaEventRecord(ev_fork, st)); tl(l, 0); }
                nc_route_down_fused(d_streams, l.sc_read, l.sc_norm, l.gate, l.down, d_router, d_latent, NEXP, LAT, EPS, st);
                if (ov) {
                    CK(cudaEventRecord(ev_rd, st));
                    if (!spec_tail) {  // spec_tail: the mixer is queued after the routed chain (below), so the GPU starts the routed chain without waiting for the host to launch the mixer
                        std::swap(st, st2);
                        CK(cudaStreamWaitEvent(st, ev_fork, 0));
                        rd_wait = true;
                        mixer_body(l); shared_early(l);
                        rd_wait = false;
                        CK(cudaEventRecord(ev_join, st));
                        tl(l, 1);
                        std::swap(st, st2);
                    }
                }
                nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            } else {
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, false, nullptr);
            if (ov && down_par_on && !(dbgp & 16)) {  // sp-mega: the latent down projection only needs the shortcut: run it beside the router gate + top-k
                dpar = true;
                CK(cudaEventRecord(ev_da, st));
                std::swap(st, st3);
                CK(cudaStreamWaitEvent(st, ev_da, 0));
                nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
                CK(cudaEventRecord(ev_db, st));
                std::swap(st, st3);
            }
            if (ov) {
                CK(cudaEventRecord(ev_fork, st));
                tl(l, 0);
                if (!spec_tail) {
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    mixer_body(l); shared_early(l);
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
            }
            if (!(dbgp & 16)) {
            nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, T, NEXP, H, st);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            }
            }
            pmark("moe_router");
            if (sub_cb) { sub_cb("shortcut", d_shortcut, (size_t)T * H * 2); sub_cb("router_f32", d_router, (size_t)T * NEXP * 4); sub_cb("topk_ids", d_topk_ids, (size_t)T * TOPK * 4); sub_cb("topk_wts", d_topk_wts, (size_t)T * TOPK * 4); }
            if (dpar) CK(cudaStreamWaitEvent(st, ev_db, 0));
            else if (!fr && !(dbgp & 16)) nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
            if (peer) {
                peer->dispatch(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, st);  // GPU1 starts now, finish() below joins it
                peer->run_local(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, d_e8p, xs, st);
            } else if (tier.full) {
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes only (wrong tokens): 1 = no routed experts, 2 = no LM head
                if (!(dbg_skip & 1))
                ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                           d_zroute, st);
            } else if (defer_pool) {
                run_moe_pool(l, T, 1);
                hts(1);
            } else if (spec_tail) {
                // sp-moe: the routed tail (combine, norm, up projection) is queued right behind the early expert launch, BEFORE the host has looked at the ids; a layer whose ids
                // show a miss repeats combine + tail after the miss work. The mixer runs on the 2nd stream meanwhile, so the routed chain is no longer the critical path.
                run_moe_pool(l, T, 4);
                moe_tail(l, fr);
                {  // the mixer, on the 2nd stream, queued only now
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    if (fr) rd_wait = true;
                    mixer_body(l); shared_early(l);
                    rd_wait = false;
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
                run_moe_pool(l, T, 5);
                if (pp.redo) moe_tail(l, fr);
            } else {
                run_moe_pool(l, T);
            }
            if (!defer_pool) {
                pmark("moe_experts");
                if (sub_cb) { sub_cb("latent", d_latent, (size_t)T * LAT * 2); sub_cb("zroute", d_zroute, (size_t)T * LAT * 2); }
                if (!peer && !spec_tail) moe_tail(l, fr);  // peer mode joins GPU1 after the mixer and the shared expert (below) so the two overlap
                pmark("moe_norm_up");
                if (sub_cb) sub_cb("routed_out", d_routed_out, (size_t)T * H * 2);
            }
        }
        if (ov) tl(l, 2);
        if (ov) CK(cudaStreamWaitEvent(st, ev_join, 0));
        else if (l.mixer) mixer_body(l);
        hts(2);
        if (l.ffn == 1) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter);
            nc_clamped_relu2_inplace(d_dense_inter, (int64_t)T * 12288, CLAMP, st);
            qlin_write(l.d_w2, d_dense_inter, T, false, l.f_write, l.f_ret, d_ffn_out, nullptr);
        } else if (l.ffn == 2 && sh_early_done) {
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
            hts(3);
        } else if (l.ffn == 2) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            if (!(dbgp & 8)) qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
            if (sub_cb) { sub_cb("ffn_in", d_ffn_in, (size_t)T * H * 2); sub_cb("shared_inter", d_shared_inter, (size_t)T * IDIM * 2); }
            const bool late_write = defer_pool || peer;  // the routed output is produced after the shared expert: no epilogue fusion
            if (late_write) { if (!(dbgp & 8)) qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out); }
            else qlin_write(l.sh_w2, d_shared_inter, T, true, l.f_write, l.f_ret, d_shared_out, d_routed_out);
            hts(3);
            if (defer_pool) {  // routed tail: the copies issued before the mixer have had the mixer + shared expert to finish
                run_moe_pool(l, T, 3);  // wait for the router ids (the mixer + shared expert are queued), classify, start the copies / CPU experts
                hts(4);
                if (T <= 8) run_moe_pool(l, T, 2);  // one launch of the resident + promoted experts after the copies, CPU experts, combine (a prefill chunk did all of it in phase 3)
                hts(5);
                pmark("moe_experts");
                nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
                nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
                pmark("moe_norm_up");
            }
            if (peer) {
                peer->finish(l.moe_slot, T, d_topk_ids, d_topk_wts, xs, d_zroute, st);
                nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
                nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
            }
            if (late_write) nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
        }
        pmark(l.ffn == 1 ? "ffn_dense" : (l.ffn == 2 ? "ffn_moe_rest" : "other"));
        hts(6);
        if (ht_on && T == 1 && l.ffn == 2 && defer_pool) {
            ht_acc[0] += ht_t[1] - ht_t[0]; ht_acc[1] += ht_t[2] - ht_t[1]; ht_acc[2] += ht_t[3] - ht_t[2]; ht_acc[3] += ht_t[4] - ht_t[3];
            ht_acc[4] += ht_t[5] - ht_t[4]; ht_acc[5] += ht_t[6] - ht_t[5]; ++ht_cnt;
            if (ht_cnt % 1792 == 0) std::fprintf(stderr, "[ht] per MoE layer (us, host clock): start->pool1 %.0f, mixer enqueue %.0f, shared enqueue %.0f, wait+classify %.0f, phase2 launch %.0f, tail %.0f\n", 1e6 * ht_acc[0] / ht_cnt, 1e6 * ht_acc[1] / ht_cnt, 1e6 * ht_acc[2] / ht_cnt, 1e6 * ht_acc[3] / ht_cnt, 1e6 * ht_acc[4] / ht_cnt, 1e6 * ht_acc[5] / ht_cnt);
        }
        if (sub_cb && l.ffn == 2) sub_cb("shared_out", d_shared_out, (size_t)T * H * 2);
        if (ov) tl(l, 3);
        if (pfw) pf_pending = true;
    };
    // T == 1 decode in FULL mode: the position-independent runs of layers (everything but the DSA layers, whose kernels take
    // the KV position as an argument) are captured once as CUDA graphs and replayed with one launch per run
    const bool graphs = use_graph && acfg.graphs && T <= acfg.graph_max_t && tier.full && (!peer || peer->use_direct(T)) && taps_dir.empty() && !prof;
    const int nl = (int)L.size();
    for (int i = 0; i < nl;) {
        if (graphs && L[(size_t)i].mixer != 2) {
            int j = i;
            while (j < nl && L[(size_t)j].mixer != 2) ++j;
            const uint64_t key = ((uint64_t)i * 1000 + (uint64_t)j) * 64 + (uint64_t)T * 2 + (record_hist ? 1u : 0u);
            cudaGraphExec_t ge = nullptr;
            for (auto& g : seg_graphs) if (g.first == key) ge = g.second;
            if (!ge) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = i; k < j; ++k) run_layer(L[(size_t)k]);
                if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(key, ge);
            }
            CK(cudaGraphLaunch(ge, st));
            bi += j - i;
            i = j;
            continue;
        }
        run_layer(L[(size_t)i]);
        if (!taps_dir.empty() && pos == 0) {
            const int nt = std::min(T, 24);
            std::vector<float> h((size_t)nt * R * H);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), d_streams, h.size() * 4, cudaMemcpyDeviceToHost));
            char fn[512];
            std::snprintf(fn, sizeof fn, "%s/block_%02d.bin", taps_dir.c_str(), bi);
            FILE* f = std::fopen(fn, "wb");
            if (f) { std::fwrite(h.data(), 4, h.size(), f); std::fclose(f); }
