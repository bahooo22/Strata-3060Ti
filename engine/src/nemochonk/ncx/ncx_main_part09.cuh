// ncx: ncx_main_part09.cuh - part 09 of the ncx_main split
#if !defined(STRATA_USE_HIP)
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
    if (!d_gdp_qc || !d_gdp_kc || !d_gdp_vc) {
        std::fprintf(stderr, "[ncx] FATAL: GDP conv scratch unavailable for T=%d (pp_on=%d)\n", T, pp_on ? 1 : 0);
        std::exit(2);
    }
    nc_gdp_conv1d_silu_qkv(pq, d_gdp_qc, g.q_conv, g.conv_w, DQ, pk, d_gdp_kc, g.k_conv, g.conv_w + (size_t)DQ * 4, DK, pv, d_gdp_vc,
                           g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, DV, T, st, rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr,
                           rec ? g.v_hist : nullptr);
    pmark("g_conv");
    const bool use_wy = (T >= 32) && !rec && !no_wy && acfg.gdp_wy && d_gdp_wy != nullptr;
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
    bf16_linear(d_normed, d.wk, d_dsa_k, T, ATT_HD, H);
    bf16_linear(d_normed, d.wv, d_dsa_v, T, ATT_HD, H);
    bf16_linear(d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H);
    nc_kv_cache_append(d_dsa_k, d_dsa_v, d.kc, d.vc, p0, T, ATT_HD, st, kv_type);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    nc_idx_k_cache_append(d_idx_kn, d.ikc, p0, T, IDX_HD, st);
    const int32_t* sparse = nullptr;
    if (p0 + T > DSA_TOPK) {
        bf16_linear(d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        bf16_linear(d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H);
        static const bool topk_fast = !std::getenv("NCX_TOPK_FAST") || std::atoi(std::getenv("NCX_TOPK_FAST")) != 0;
        const bool det_topk = topk_fast || (p0 + T <= 8192);
        const int base_tile = idx_tile();
        int dyn_tile = base_tile;
        if (idx_scores_elems > 0 && p0 + T > 0) {
            const size_t fit = idx_scores_elems / (size_t)(p0 + T);
            dyn_tile = std::max(base_tile, (int)std::min<size_t>((size_t)T, fit));
            if (dyn_tile > base_tile && dyn_tile >= 32) dyn_tile = std::max(base_tile, dyn_tile & ~31);
        }
        static const bool idx_fast = !std::getenv("NCX_IDX_FAST") || std::atoi(std::getenv("NCX_IDX_FAST")) != 0;
        const int smv = nc_device_sm_version(0);
        for (int t0 = 0; t0 < T; t0 += dyn_tile) {
            const int tc = std::min(dyn_tile, T - t0);
            const bool did_fast_idx = det_topk && idx_fast &&
                ncx::launch_dsa_indexer_scores_fast(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS,
                                                    d.ikc, d_idx_scores, p0 + t0, tc, IDX_HEADS, IDX_HD, smv, st);
            if (!did_fast_idx) {
                nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, d.ikc, d_idx_scores,
                                    d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                    smv >= 80, det_topk);
            }
            if (det_topk) {
                if (topk_fast) ncx::launch_topk_det_fast(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
                else ncx::launch_topk_det(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
            }
        }
        if (!det_topk) ncx::launch_sort_topk_rows(d_idx_topk, T, DSA_TOPK, st);
        sparse = d_idx_topk;
    }
    pmark("dsa_idx");
    if (sub_cb) { sub_cb("dsa_q", d_dsa_q, (size_t)T * ATT_HEADS * ATT_HD * 2); sub_cb("idx_scoresW", d_idx_w, (size_t)T * IDX_HEADS * 2); if (sparse) { sub_cb("idx_topk", d_idx_topk, (size_t)T * DSA_TOPK * 4); } }
    static const bool mqa_wr = !std::getenv("NCX_MQA_WR") || std::atoi(std::getenv("NCX_MQA_WR")) != 0;
    if (!(mqa_wr && kv_type == NcKvType::BF16 && T > 8 && ncx::launch_mqa_prefill_whole_row(d_dsa_q, (const bf16*)d.kc, (const bf16*)d.vc, sparse, DSA_TOPK, d_dsa_o, p0, T, ATT_HEADS, nc_device_sm_version(0), st))) {
        const size_t need_split_slots = (T <= 8) ? (size_t)T * 32 : ((T <= 16 && p0 + T >= 512) ? (size_t)T * 4 : (size_t)T);
        if (!d_split_o || !d_split_ml || need_split_slots > split_slots_cap) {
            std::fprintf(stderr, "[ncx] FATAL: MQA fallback split scratch insufficient (T=%d, p0=%d, pp_on=%d, need=%zu, cap=%zu, ptrs=%p/%p)\n",
                         T, p0, pp_on ? 1 : 0, need_split_slots, split_slots_cap, (void*)d_split_o, (void*)d_split_ml);
            std::exit(2);
        }
        nc_mqa_attention(d_dsa_q, d.kc, d.vc, sparse, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, p0, T, ATT_HEADS, ATT_HD, st, nullptr,
                         kv_type, nc_device_sm_version(0) >= 80);
    }
    pmark("dsa_mqa");
    if (sub_cb) sub_cb("dsa_o", d_dsa_o, (size_t)T * ATT_HEADS * ATT_HD * 2);
    if (skip_wo) return;
    qlin(d.wo, d_dsa_o, T, d_mixer);
}

void Engine::forward(const int* ids, int T) {
    if (pp_on && T <= 8) pp_end();  // decode steps / verify windows run on the captured graphs of the small scratch
    ++promo_gen;
    if (T > (pp_on ? Tcap : Tmax) || pos + T > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits\n", T, pos); std::exit(4); }
    const double th_fwd0 = now_s();
    static const bool fwd_time = std::getenv("NCX_FWD_TIME") != nullptr;
    static cudaEvent_t ea = nullptr, eb = nullptr;
    if (fwd_time && T == 1) { if (!ea) { cudaEventCreate(&ea); cudaEventCreate(&eb); } cudaEventRecord(ea, st); }
    if (kv_elastic) {
        if (!ensure_kv_for(pos + T)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + T); std::exit(5); }
    }
    pmark("start");
    kv_ensure(pos + T);
    if (peer) peer->begin_token(T, CLAMP);  // direct mode: the peer card runs the whole step as one graph, handshakes by mailbox
    embed_rows(ids, T);
    nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    int bi = 0;
    static const int dbgp = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes: 4 = no GDP layers, 8 = no shared experts, 16 = no router/down/up of the routed branch
    static const bool wstep_env = !std::getenv("NCX_WIDE_STEP") || std::atoi(std::getenv("NCX_WIDE_STEP")) != 0;
    const bool use_wstep = !pack.is_gguf && wstep_env && T <= 8 && R == 3 && (H & 3) == 0 && taps_dir.empty() && !tap_cb && !sub_cb && !fuse_decode_ok(T) && dbgp == 0 && !spec_on;
    struct PendingWrite {
        const bf16* u0 = nullptr;
        const bf16* u1 = nullptr;
        const float* wp = nullptr;
        const float* rp = nullptr;
    } pw;
    auto pending_after = [&](const Layer& l) -> PendingWrite {
        if (l.ffn == 2) return {d_routed_out, d_shared_out, l.f_write, l.f_ret};
        if (l.ffn == 1) return {d_ffn_out, nullptr, l.f_write, l.f_ret};
        if (l.mixer != 0) return {d_mixer, nullptr, l.a_write, l.a_ret};
        return {};
    };
    auto flush_wstep = [&](const float* rp0, const bf16* nw0, bf16* out0,
                           const float* rp1, const bf16* nw1, bf16* out1) {
        ncx::launch_wide_step(d_streams, pw.u0, pw.u1, pw.wp, pw.rp, MAX_FORGET,
                              rp0, nw0, out0, rp1, nw1, out1, T, H, EPS, st);
        pw = {};
    };
    bool rd_wait = false;
    bool normed_ready = false;
    bool ffn_in_ready = false;
    auto mixer_body = [&](Layer& l, bool fuse_ffn_read) {
        if ((dbgp & 4) && l.mixer == 1) return;
        if (!normed_ready) nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
        if (l.mixer == 1) run_gdp(l, T, true);
        else run_dsa(l.dsa, pos, T, true);
        if (rd_wait) CK(cudaStreamWaitEvent(st, ev_rd, 0));  // the routed branch has finished reading the streams
        const QLin& wo = (l.mixer == 1) ? l.gdp.wo : l.dsa.wo;
        bf16* m_in = (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o);
        if (use_wstep && fuse_ffn_read) {
            qlin(wo, m_in, T, d_mixer);
            ncx::launch_wide_step(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET,
                                  l.f_read, l.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr, T, H, EPS, st);
            ffn_in_ready = true;
        } else if (use_wstep && l.ffn == 0) {
            qlin(wo, m_in, T, d_mixer);
            pw = {d_mixer, nullptr, l.a_write, l.a_ret};
        } else {
            qlin_write(wo, m_in, T, false, l.a_write, l.a_ret, d_mixer, nullptr);
        }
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
        if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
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
        if (fr_) nc_rmsnorm_up_fused(d_zroute, l.latent_norm, l.up, d_routed_out, H, EPS, st);
        else if (!(dbgp & 16)) {
            nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
            bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
        }
    };
    const bool direct_pin_ok = tier.direct_pin && T <= 8 && !pp_on && !peer && taps_dir.empty() && !sub_cb;
    auto run_layer = [&](Layer& l) {
        hts(0);
        sh_early_done = false;
        normed_ready = false;
        ffn_in_ready = false;
        // nc-fastmtp: the routed experts read the PRE-mixer residual (ShortcutMoE), so a decode window runs the mixer on a second stream
        // beside the router / host id round trip / experts / up projection (BW-big entry of the arch table; NCX_OVERLAP=0 turns it off)
        const bool ov = l.ffn == 2 && l.mixer && acfg.shortcut_overlap && st2 && T <= 8 && !prof && !sub_cb && !peer && ((!tier.full && !direct_pin_ok) || overlap_in_graphs);
        const bool defer_pool = l.ffn == 2 && !tier.full && !direct_pin_ok && pool_overlap && !ov && (T <= 8 || (pp_defer && pp_cls_ok("NCX_PP_DEFER") && (std::getenv("NCX_PP_DEFER") || (double)arch.vram_bytes >= 7.5 * 1073741824.0))) && taps_dir.empty() && !sub_cb && !peer;
        const bool spec_tail = spec_on && ov && !tier.full && !direct_pin_ok && early_on && d_tab_all && taps_dir.empty();
        const bool fuse_mix_ffn = use_wstep && l.mixer != 0 && ((ov && sh_early_on) || (!ov && (l.ffn == 1 || l.ffn == 2)));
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
            auto pf_qlin = [&](const QLin& w, bool with_sc, size_t cap_bytes = 0) {
                auto go = [&](const void* p, size_t b) {
                    if (!p || !b) return;
                    if (cap_bytes && b > cap_bytes) b = cap_bytes;
                    ncx::launch_l2_prefetch(p, b, d_pf_sink, pfb, stp);
                };
                if (w.q) {
                    go(w.q, (size_t)w.N * w.K);
                    if (with_sc) go(w.sc, (size_t)w.N * w.K / 64 * 4);
                } else if (w.code == ncx::C_S4_K) {
                    go(w.raw, (size_t)w.N * w.K / 2);
                    if (with_sc) { go(w.sd, (size_t)w.N * w.K / 256 * 2); go(w.su, (size_t)w.N * w.K / 256 * 4); }
                } else if (w.code == ncx::C_S3_K) {
                    go(w.raw, (size_t)w.N * w.K / 4);
                    go(w.hi, (size_t)w.N * w.K / 8);
                    if (with_sc) { go(w.sd, (size_t)w.N * w.K / 256 * 2); go(w.su, (size_t)w.N * w.K / 256 * 4); }
                } else if (w.code == ncx::C_MXFP4) {
                    go(w.raw, (size_t)w.N * w.K / 2);
                    if (with_sc) go(w.hi, (size_t)w.N * w.K / 32);
                } else if (w.is_iq()) {
                    go(w.raw, (size_t)ncx::matrix_bytes(w.code, (uint64_t)w.N, (uint64_t)w.K));
                }
            };
            if ((pfm & 1) && l.ffn == 2 && !sh_will_early) {
                pf_qlin(l.sh_w1, false);
                pf_qlin(l.sh_w2, false);
            }
            if ((pfm & 2) && li + 1 < L.size() && L[li + 1].mixer == 1) {
                if (L[li + 1].gdp.split_in) {
                    for (int pi = 0; pi < 4; ++pi) pf_qlin(L[li + 1].gdp.w_in_parts[pi], false);
                } else {
                    pf_qlin(L[li + 1].gdp.w_in, true);
                }
            }
            if ((pfm & 4) && li + 1 == L.size()) pf_qlin(lm_head, false, (size_t)96 << 20);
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
                        mixer_body(l, false); shared_early(l);
                        rd_wait = false;
                        CK(cudaEventRecord(ev_join, st));
                        tl(l, 1);
                        std::swap(st, st2);
                    }
                }
                nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            } else {
            if (use_wstep) {
                if (l.mixer != 0) {
                    flush_wstep(l.sc_read, l.sc_norm, d_shortcut, l.a_read, l.attn_norm, d_normed);
                    normed_ready = true;
                } else {
                    flush_wstep(l.sc_read, l.sc_norm, d_shortcut, nullptr, nullptr, nullptr);
                }
            } else {
                nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, pack.is_gguf, nullptr);
            }
            if (ov && down_par_on && !(dbgp & 16)) {  // sp-mega: the latent down projection only needs the shortcut: run it beside the router gate + top-k
                dpar = true;
                CK(cudaEventRecord(ev_da, st));
                std::swap(st, st3);
                CK(cudaStreamWaitEvent(st, ev_da, 0));
                bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
                CK(cudaEventRecord(ev_db, st));
                std::swap(st, st3);
            }
            if (ov) {
                CK(cudaEventRecord(ev_fork, st));
                tl(l, 0);
                if (!spec_tail) {
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    mixer_body(l, fuse_mix_ffn); shared_early(l);
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
            }
            if (!(dbgp & 16)) {
            bf16_linear(d_shortcut, l.gate, d_router, T, NEXP, H);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            }
            }
            pmark("moe_router");
            if (sub_cb) { sub_cb("shortcut", d_shortcut, (size_t)T * H * 2); sub_cb("router_f32", d_router, (size_t)T * NEXP * 4); sub_cb("topk_ids", d_topk_ids, (size_t)T * TOPK * 4); sub_cb("topk_wts", d_topk_wts, (size_t)T * TOPK * 4); }
            if (dpar) CK(cudaStreamWaitEvent(st, ev_db, 0));
            else if (!fr && !(dbgp & 16)) bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
            if (peer) {
                peer->dispatch(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, st);  // GPU1 starts now, finish() below joins it
                if (!tier.full) run_moe_pool(l, T);
                else peer->run_local(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, d_e8p, xs, st);
            } else if (tier.full || direct_pin_ok) {
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes only (wrong tokens): 1 = no routed experts, 2 = no LM head
                if (!(dbg_skip & 1)) {
#if defined(STRATA_USE_HIP)
                if (pack.is_gguf) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
                }
#endif
                ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                           d_zroute, st);
                }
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
                    mixer_body(l, false); shared_early(l);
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
                if (sub_cb && !peer_pool) { sub_cb("latent", d_latent, (size_t)T * LAT * 2); sub_cb("zroute", d_zroute, (size_t)T * LAT * 2); }
                if (!peer && !spec_tail) moe_tail(l, fr);  // peer mode joins GPU1 after the mixer and the shared expert (below) so the two overlap
                pmark("moe_norm_up");
                if (sub_cb && !peer_pool) sub_cb("routed_out", d_routed_out, (size_t)T * H * 2);
            }
        } else if (use_wstep) {
            if (l.mixer != 0) {
                flush_wstep(l.a_read, l.attn_norm, d_normed, nullptr, nullptr, nullptr);
                normed_ready = true;
            } else if (l.ffn == 1) {
                flush_wstep(l.f_read, l.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr);
                ffn_in_ready = true;
            }
        }
        if (ov) tl(l, 2);
        if (ov) CK(cudaStreamWaitEvent(st, ev_join, 0));
        else if (l.mixer) mixer_body(l, fuse_mix_ffn);
        hts(2);
        if (l.ffn == 1) {
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter);
            const bool fuse_dact = (T <= 8 && !l.d_w2.bf && !sub_cb);
            if (!fuse_dact) nc_clamped_relu2_inplace(d_dense_inter, (int64_t)T * 12288, CLAMP, st);
            if (use_wstep) {
                if (fuse_dact) qlin_act(l.d_w2, d_dense_inter, T, d_ffn_out);
                else qlin(l.d_w2, d_dense_inter, T, d_ffn_out);
                pw = {d_ffn_out, nullptr, l.f_write, l.f_ret};
            } else {
                qlin_write(l.d_w2, d_dense_inter, T, fuse_dact, l.f_write, l.f_ret, d_ffn_out, nullptr);
            }
        } else if (l.ffn == 2 && sh_early_done) {
            if (use_wstep) pw = {d_routed_out, d_shared_out, l.f_write, l.f_ret};
            else nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
            hts(3);
        } else if (l.ffn == 2) {
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            if (!(dbgp & 8)) qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
            if (sub_cb) { sub_cb("ffn_in", d_ffn_in, (size_t)T * H * 2); sub_cb("shared_inter", d_shared_inter, (size_t)T * IDIM * 2); }
            const bool late_write = defer_pool || peer || use_wstep;  // the routed output is produced after the shared expert (or deferred via wide_step)
            if (late_write) { if (!(dbgp & 8)) qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out); }
            else qlin_write(l.sh_w2, d_shared_inter, T, true, l.f_write, l.f_ret, d_shared_out, d_routed_out);
            hts(3);
            if (defer_pool) {  // routed tail: the copies issued before the mixer have had the mixer + shared expert to finish
                run_moe_pool(l, T, 3);  // wait for the router ids (the mixer + shared expert are queued), classify, start the copies / CPU experts
                hts(4);
                if (T <= 8) run_moe_pool(l, T, 2);  // one launch of the resident + promoted experts after the copies, CPU experts, combine (a prefill chunk did all of it in phase 3)
                hts(5);
                pmark("moe_experts");
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
                pmark("moe_norm_up");
            }
            if (peer) {
                peer->finish(l.moe_slot, T, d_topk_ids, d_topk_wts, xs, d_zroute, st);
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
                if (sub_cb && peer_pool) {
                    sub_cb("latent", d_latent, (size_t)T * LAT * 2);
                    sub_cb("zroute", d_zroute, (size_t)T * LAT * 2);
                    sub_cb("routed_out", d_routed_out, (size_t)T * H * 2);
                }
            }
            if (use_wstep) pw = {d_routed_out, d_shared_out, l.f_write, l.f_ret};
            else if (late_write) nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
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
    // T <= graph_max_t decode in FULL or direct-mapped pinned RAM mode: position-independent runs of layers (everything
    // except DSA layers, whose kernels take KV position) are captured once as graphs and replayed with one launch per run.
    const bool graphs = use_graph && acfg.graphs && T <= acfg.graph_max_t && (tier.full || direct_pin_ok) && (!peer || peer->use_direct(T)) && taps_dir.empty() && !prof;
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
            if (use_wstep) pw = pending_after(L[(size_t)(j - 1)]);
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
            if (L[(size_t)i].mixer == 2) {  // KV rows of the DSA layers (debug: elastic vs plain KV)
                const Dsa& dd = L[(size_t)i].dsa;
                const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
                const struct { const void* p; size_t rb; const char* n; } kvs[] = {{dd.kc, kv_rb, "k"}, {dd.vc, kv_rb, "v"}, {dd.ikc, (size_t)IDX_HD * 2, "ik"}};
                for (const auto& kv : kvs) {
                    std::vector<uint8_t> hk((size_t)nt * kv.rb);
                    CK(cudaMemcpy(hk.data(), kv.p, hk.size(), cudaMemcpyDeviceToHost));
                    std::snprintf(fn, sizeof fn, "%s/kv_%02d_%s.bin", taps_dir.c_str(), bi, kv.n);
                    FILE* g = std::fopen(fn, "wb");
                    if (g) { std::fwrite(hk.data(), 1, hk.size(), g); std::fclose(g); }
                }
            }
        }
        if (tap_cb) tap_cb(bi, T);
        ++bi;
        cudaError_t e = cudaGetLastError();
#if defined(STRATA_USE_HIP)
        // hipBLASLt probes solutions it does not ship for the card ("Cannot find the function Cijk_...") and leaves hipErrorInvalidValue sticky in the
        // runtime; results are unaffected (checked by the golden run), so it is not a kernel failure. NCX_ERR_TRACE=1 names where it appears.
        if (e == cudaErrorInvalidValue) e = cudaSuccess;
#endif
        if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error after block %d (lid %d): %s\n", bi - 1, L[(size_t)i].lid, cudaGetErrorString(e)); std::exit(5); }
        ++i;
    }
    if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
    if (use_wstep) flush_wstep(readout, final_norm, d_final_h, nullptr, nullptr, nullptr);
    else nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, pack.is_gguf, nullptr);
    pmark("lastnorm");
    pflush();
    pos += T;
    if (tl_on && T == 1 && !tl_ev.empty()) {
        CK(cudaStreamSynchronize(st));
        CK(cudaStreamSynchronize(st2));
        double mix = 0, rt = 0, tot = 0, mx = 0;
        int nlay = 0;
        for (size_t li = 0; li < L.size(); ++li) {
            if (!tl_rec[li]) continue;
            tl_rec[li] = 0;
            float a = 0, b = 0, c = 0;
            CK(cudaEventElapsedTime(&a, tl_ev[li * 4 + 0], tl_ev[li * 4 + 1]));
            CK(cudaEventElapsedTime(&b, tl_ev[li * 4 + 0], tl_ev[li * 4 + 2]));
            CK(cudaEventElapsedTime(&c, tl_ev[li * 4 + 0], tl_ev[li * 4 + 3]));
            mix += a; rt += b; tot += c; mx += std::max(a, b); ++nlay;
        }
        tl_acc[0] += mix; tl_acc[1] += rt; tl_acc[2] += tot; tl_acc[3] += mx; ++tl_n;
        if (tl_n % 64 == 0) std::fprintf(stderr, "[tl] per token over %d overlapped layers (ms): mixer chain %.3f, routed chain %.3f, max of the two %.3f, fork->layer end %.3f; the routed chain is exposed by %.3f ms (max - mixer)\n", nlay, tl_acc[0] / tl_n, tl_acc[1] / tl_n, tl_acc[3] / tl_n, tl_acc[2] / tl_n, (tl_acc[3] - tl_acc[0]) / tl_n);
    }
    if (fwd_time && T == 1) {
        static double acc = 0, gacc = 0;
        static int n = 0;
        cudaEventRecord(eb, st);
        const double th1 = now_s();
        cudaEventSynchronize(eb);
        float ms = 0;
        cudaEventElapsedTime(&ms, ea, eb);
        acc += th1 - th_fwd0;
        gacc += ms;
        if (++n % 64 == 0) std::fprintf(stderr, "[fwd-time] host enqueue %.3f ms, GPU0 forward span %.3f ms per T=1 step (%d steps)\n", 1e3 * acc / n, gacc / n, n);
    }
}

// logits of final-hidden rows [row0, row0+n) -> d_logits [n, VOCAB]
void Engine::logits(int row0, int n) {
    static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
    if ((dbg_skip & 2) && n == 1) return;
    qlin_f32(lm_head, d_final_h + (size_t)row0 * H, n, d_logits);
}

#include "ncx_dmtp.inc"
#include "ncx_fastmtp.inc"
#include "ncx_fastmtp_prof.inc"
#include "ncx_fastmtp_ident2.inc"
#include "ncx_spec2.inc"
#include "ncx_spec2_cmd.inc"
#include "ncx_serve.inc"
#include "ncx_tkbench.inc"
#include "ncx_peer_engine.inc"

