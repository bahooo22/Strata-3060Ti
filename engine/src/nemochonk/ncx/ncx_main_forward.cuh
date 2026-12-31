// ncx: ncx_main_forward.cuh - part 09 of the ncx_main split. Engine::forward, logits, top64, parse_ids, cmd_info, cmd_s5check
    static const bool mqa_wr = !std::getenv("NCX_MQA_WR") || std::atoi(std::getenv("NCX_MQA_WR")) != 0;
    if (batch_decode) {
        for (int r = 0; r < T; ++r) {
            const DsaCache& rc = d.cache(row_slot[r]);
            nc_mqa_attention(d_dsa_q + (size_t)r * ATT_HEADS * ATT_HD, rc.kc, rc.vc,
                             sparse ? sparse + (size_t)r * DSA_TOPK : nullptr, DSA_TOPK,
                             d_dsa_o + (size_t)r * ATT_HEADS * ATT_HD, d_split_o, d_split_ml, row_pos[r], 1,
                             ATT_HEADS, ATT_HD, st, nullptr, kv_type, nc_device_sm_version(0) >= 80);
        }
    } else if (record_hist && T > 8) {
        // E9: wide verify windows tile MQA in <= 8-token chunks so split-K reduction stays 0-ULP identical to T = 1.
        const bool use_tc_mqa = nc_device_sm_version(0) >= 80;
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int tb = std::min(8, T - t0);
            const size_t need_split_slots = (size_t)tb * 32;
            if (!d_split_o || !d_split_ml || need_split_slots > split_slots_cap) {
                std::fprintf(stderr, "[ncx] FATAL: MQA wide-verify split scratch insufficient (tb=%d, cap=%zu)\n", tb, split_slots_cap);
                std::exit(2);
            }
            nc_mqa_attention(d_dsa_q + (size_t)t0 * ATT_HEADS * ATT_HD,
                             dcache.kc, dcache.vc,
                             sparse ? sparse + (size_t)t0 * DSA_TOPK : nullptr,
                             DSA_TOPK,
                             d_dsa_o + (size_t)t0 * ATT_HEADS * ATT_HD,
                             d_split_o, d_split_ml, p0 + t0, tb, ATT_HEADS, ATT_HD, st, nullptr,
                             kv_type, use_tc_mqa);
        }
    } else if (!(mqa_wr && kv_type == NcKvType::BF16 && T > 8 && ncx::launch_mqa_prefill_whole_row(d_dsa_q, (const bf16*)dcache.kc, (const bf16*)dcache.vc, sparse, DSA_TOPK, d_dsa_o, p0, T, ATT_HEADS, nc_device_sm_version(0), 0, st))) {
        const size_t need_split_slots = (T <= 8) ? (size_t)T * 32 : ((T <= 16 && p0 + T >= 512) ? (size_t)T * 4 : (size_t)T);
        if (!d_split_o || !d_split_ml || need_split_slots > split_slots_cap) {
            std::fprintf(stderr, "[ncx] FATAL: MQA fallback split scratch insufficient (T=%d, p0=%d, pp_on=%d, need=%zu, cap=%zu, ptrs=%p/%p)\n",
                         T, p0, pp_on ? 1 : 0, need_split_slots, split_slots_cap, (void*)d_split_o, (void*)d_split_ml);
            std::exit(2);
        }
        nc_mqa_attention(d_dsa_q, dcache.kc, dcache.vc, sparse, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, p0, T, ATT_HEADS, ATT_HD, st, nullptr,
                         kv_type, nc_device_sm_version(0) >= 80);
    }
    pmark("dsa_mqa");
    if (sub_cb) sub_cb("dsa_o", d_dsa_o, (size_t)T * ATT_HEADS * ATT_HD * 2);
    if (skip_wo) return;
    qlin(d.wo, d_dsa_o, T, d_mixer);
}

void Engine::forward(const int* ids, int T) {
    if (pp_on && (T <= 8 || record_hist)) pp_end();  // decode steps / verify windows run on the captured graphs of the small scratch
    if ((T <= 8 || record_hist) && (d_tmp_kv_k || d_tmp_kv_ik)) {
        CK(cudaStreamSynchronize(st));
        release_tmp_kv_mirror();
    }
    ++promo_gen;
    if (T > (pp_on ? Tcap : Tmax) || pos + T > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits (pp_on=%d Tcap=%d Tmax=%d max_ctx=%d)\n", T, pos, pp_on ? 1 : 0, Tcap, Tmax, max_ctx); std::fflush(stderr); std::exit(4); }
    const double th_fwd0 = now_s();
    static const bool fwd_time = std::getenv("NCX_FWD_TIME") != nullptr;
    static cudaEvent_t ea = nullptr, eb = nullptr;
    if (fwd_time && T == 1) { if (!ea) { cudaEventCreate(&ea); cudaEventCreate(&eb); } cudaEventRecord(ea, st); }
    if (kv_elastic && !batch_decode) {
        if (!ensure_kv_for(pos + T)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + T); std::exit(5); }
    }
    if (kv_stream_on) ensure_kv_host_for(pos + T);
    pmark("start");
    kv_ensure(pos + T);
#if !defined(STRATA_USE_HIP)
    if (tp_on() && tp_rank == 0 && tp_peer) {
        tp_drain();
        tp_ids_buf.assign(ids, ids + T);
        const bool hist = record_hist;
        tp_job = tp_w->submit([this, T, hist] {
            tp_peer->forward_tp2_worker(tp_ids_buf.data(), T, hist);
        });
    }
#endif
    if (peer) peer->begin_token(T, CLAMP);  // direct mode: the peer card runs the whole step as one graph, handshakes by mailbox
    if (stage_lb == 0) {  // a later stage: split_run_stage has filled d_streams
        embed_rows(ids, T);
        nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    }
    int bi = stage_lb;
    static const int dbgp = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes: 4 = no GDP layers, 8 = no shared experts, 16 = no router/down/up of the routed branch
    static const int wstep_env = std::getenv("NCX_WIDE_STEP") ? std::atoi(std::getenv("NCX_WIDE_STEP")) : -1;
    const bool wstep_on = (wstep_env >= 0) ? (wstep_env != 0) : !pack.is_gguf;
    const bool use_wstep = !tp_on() && wstep_on && T <= 8 && R == 3 && (H & 3) == 0 && taps_dir.empty() && !tap_cb && !sub_cb && !fuse_decode_ok(T) && dbgp == 0 && !spec_on;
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
                              rp0, nw0, out0, rp1, nw1, out1, T, H, EPS, st, pack.is_gguf);
        pw = {};
    };
    bool rd_wait = false;
    bool normed_ready = false;
    bool ffn_in_ready = false;
    int8_t* hip_xq = nullptr;
    float* hip_xsc = nullptr;
#if defined(STRATA_USE_HIP)
    static const bool hip_fuse_preq_env = !std::getenv("NCX_HIP_FUSE_PREQ") || std::atoi(std::getenv("NCX_HIP_FUSE_PREQ")) != 0;
    if (hip_fuse_preq_env && T <= 8 && H <= 3072 && pack.is_gguf && !sub_cb && !use_wstep && !acfg.shortcut_overlap) {
        ncx::hip_act_buf_ptrs(&hip_xq, &hip_xsc);
    }
#endif
    auto mixer_body = [&](Layer& l, bool fuse_ffn_read) {
        if ((dbgp & 4) && l.mixer == 1) return;
        const bool fpq = (!normed_ready && hip_xq != nullptr && hip_xsc != nullptr);
        if (!normed_ready) nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr, nullptr, fpq ? hip_xq : nullptr, fpq ? hip_xsc : nullptr);
        bool wo_pq = false;
        if (l.mixer == 1) run_gdp(l, T, true, fpq, hip_xq ? &wo_pq : nullptr);
        else run_dsa(l.dsa, pos, T, true, fpq);
        if (rd_wait) CK(cudaStreamWaitEvent(st, ev_rd, 0));  // the routed branch has finished reading the streams
        const QLin& wo = (l.mixer == 1) ? l.gdp.wo : l.dsa.wo;
        bf16* m_in = (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o);
        if (use_wstep && fuse_ffn_read) {
            qlin(wo, m_in, T, d_mixer, wo_pq);
            ncx::launch_wide_step(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET,
                                  l.f_read, l.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr, T, H, EPS, st, pack.is_gguf);
            ffn_in_ready = true;
        } else if (use_wstep && l.ffn == 0) {
            qlin(wo, m_in, T, d_mixer, wo_pq);
            pw = {d_mixer, nullptr, l.a_write, l.a_ret};
        } else {
            qlin_write(wo, m_in, T, false, l.a_write, l.a_ret, d_mixer, nullptr, wo_pq);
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
        if (fr_ && l.up) nc_rmsnorm_up_fused(d_zroute, l.latent_norm, l.up, d_routed_out, H, EPS, st);
        else if (!(dbgp & 16)) {
#if defined(STRATA_USE_HIP)
            static const bool fuse_norm_up = !std::getenv("NCX_FUSE_NORM_UP") || std::atoi(std::getenv("NCX_FUSE_NORM_UP")) != 0;
            if (fuse_norm_up && !l.up_q.is_iq() && l.up != nullptr && T <= 8 && LAT == 768) {
                nc_rmsnorm_up_fused_m(d_zroute, l.latent_norm, l.up, d_routed_out, T, H, EPS, st);
            } else
#endif
            {
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, T, d_routed_out);
                else bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
            }
        }
    };
    const bool direct_pin_ok = tier.direct_pin && T <= 8 && !pp_on && !peer && taps_dir.empty() && !sub_cb;
    const bool sm120_overlap_ok = sm120_overlap_on && T == 1 && !tier.full && !direct_pin_ok && !pp_on && !peer &&
                                  taps_dir.empty() && !sub_cb && ncx::sm120::overlap_healthy();
    if (sm120_overlap_ok) {
        bool need_refresh = sm120_overlap_dirty;
        for (char d : tab_dirty) if (d) { need_refresh = true; break; }
        if (need_refresh) refresh_sm120_overlap_tables();
    }
    auto run_layer = [&](Layer& l) {
        hts(0);
        sh_early_done = false;
        normed_ready = false;
        ffn_in_ready = false;
        // nc-fastmtp: the routed experts read the PRE-mixer residual (ShortcutMoE), so a decode window runs the mixer on a second stream
        // beside the router / host id round trip / experts / up projection (BW-big entry of the arch table; NCX_OVERLAP=0 turns it off)
        const bool ov = l.ffn == 2 && l.mixer && acfg.shortcut_overlap && st2 && T <= 8 && !prof && !sub_cb && !peer && ((!tier.full && !direct_pin_ok && !sm120_overlap_ok) || overlap_in_graphs);
        const bool defer_pool = l.ffn == 2 && !tier.full && !direct_pin_ok && !sm120_overlap_ok && pool_overlap && !ov && (T <= 8 || (!record_hist && pp_defer && pp_cls_ok("NCX_PP_DEFER") && (std::getenv("NCX_PP_DEFER") || (double)arch.vram_bytes >= 7.5 * 1073741824.0))) && taps_dir.empty() && !sub_cb && !peer;
        const bool near_res_p16 = !tier.full && !direct_pin_ok && !sm120_overlap_ok && tier.nhot_active > 0 && !pack.experts.empty() &&
                                  ((double)tier.nhot_active / (double)pack.experts.size() >= 0.98);
        const bool spec_active = spec_env_set ? spec_on : near_res_p16;
        const bool spec_tail = spec_active && ov && !tier.full && !direct_pin_ok && !sm120_overlap_ok && early_on && d_tab_all && taps_dir.empty();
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
            if ((pfm & 4) && li + 1 == L.size() && lm_head.q) pf_qlin(lm_head, false, (size_t)96 << 20);
            if ((pfm & 8) && li + 1 < L.size())  // the small matrices of the next layer (wo, router gate, down, up: < 8 MiB each)
                for (auto& r : L[li + 1].pf) if (r.second < ((size_t)8 << 20)) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            if ((pfm & 16) && li + 1 < L.size())
                for (auto& r : L[li + 1].pf) if (r.second >= pf_min) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            CK(cudaEventRecord(ev_pfj, stp));
        }
        // shortcut-MoE routed branch reads the PRE-mixer residual
        bool fr = false, dpar = false;
        if (l.ffn == 2) {
            const bool layer_ov = sm120_overlap_ok && ncx::sm120::overlap_supports_layer(l.moe_slot);
            pmark("pre");
            fr = fuse_decode_ok(T) && !(dbgp & 16);
            bool dual_done = false;
            if (fr && l.down) {  // wide read + norm + router GEMV + down GEMV in one launch (T == 1)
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
                if (!layer_ov) nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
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
                if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, T, d_latent);
                else bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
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
#if defined(STRATA_USE_HIP)
            static const bool fuse_bf16_multi = !std::getenv("NCX_FUSE_BF16_MULTI") || std::atoi(std::getenv("NCX_FUSE_BF16_MULTI")) != 0;
            if (fuse_bf16_multi && !dpar && !fr && !l.down_q.is_iq() && l.down != nullptr && T <= 8 && (H & 7) == 0 && (NEXP & 3) == 0 && (LAT & 3) == 0) {
                nc_bf16_linear_dual_f32_bf16(d_shortcut, l.gate, d_router, NEXP, l.down, d_latent, LAT, T, H, st);
                dual_done = true;
            } else
#endif
            {
                bf16_linear(d_shortcut, l.gate, d_router, T, NEXP, H);
            }
            if (!layer_ov) nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            }
            }
            pmark("moe_router");
            if (sub_cb) { sub_cb("shortcut", d_shortcut, (size_t)T * H * 2); sub_cb("router_f32", d_router, (size_t)T * NEXP * 4); sub_cb("topk_ids", d_topk_ids, (size_t)T * TOPK * 4); sub_cb("topk_wts", d_topk_wts, (size_t)T * TOPK * 4); }
            if (dpar) CK(cudaStreamWaitEvent(st, ev_db, 0));
            else if (!fr && !dual_done && !(dbgp & 16)) {
                if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, T, d_latent);
                else bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
            }
            if (peer) {
#if defined(STRATA_USE_HIP)
                if (pack.iq_experts()) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, nullptr);
                }
#endif
                peer->dispatch(l.moe_slot, T, d_topk_ids, d_topk_wts, d_latent, CLAMP, st);  // GPU1 starts now, finish() below joins it
                if (!tier.full) run_moe_pool(l, T);
                else {
#if defined(STRATA_USE_HIP)
                    if (pack.iq_experts()) {
                        const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(l.moe_slot));
                    }
#endif
                    peer->run_local(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, d_e8p, xs, st);
                }
            } else if (layer_ov) {
                if (!ncx::sm120::overlap_launch_layer(l.moe_slot, d_router, d_latent, d_zroute, st)) {
                    std::fprintf(stderr, "[ncx-sm120] OverlappedMoe launch failed on layer %d; falling back to pool path\n", l.moe_slot);
                    nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
                    run_moe_pool(l, T);
                }
            } else if (tier.full || direct_pin_ok) {
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes only (wrong tokens): 1 = no routed experts, 2 = no LM head
                if (!(dbg_skip & 1)) {
#if defined(STRATA_USE_HIP)
                if (pack.iq_experts()) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(l.moe_slot));
                }
#endif
                bool ran_sm120 = false;
                if (tier.full && sm120_v3_routed_on && (T <= 8 || (record_hist && T <= HIST_SLOTS)) && d_sm120_w1_ptrs && d_sm120_w2_ptrs &&
                    (size_t)l.moe_slot < sm120_v3_layer_ok.size() && sm120_v3_layer_ok[(size_t)l.moe_slot]) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ran_sm120 = ncx::sm120::v3_launch_routed_experts(
                        dm.c1, dm.c2,
                        d_sm120_w1_ptrs + (size_t)l.moe_slot * NEXP,
                        d_sm120_w2_ptrs + (size_t)l.moe_slot * NEXP,
                        d_topk_ids, d_topk_wts, d_latent, T, CLAMP, d_zroute, st);
                }
                if (!ran_sm120 && tier.full && sm120_iq_on && T <= 8 && d_sm120_w1_ptrs && d_sm120_w2_ptrs &&
                    (size_t)l.moe_slot < sm120_layer_ok.size() && sm120_layer_ok[(size_t)l.moe_slot]) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    const bool layer_zs = sm120_zs_on && (size_t)l.moe_slot < sm120_zs_layer.size() && sm120_zs_layer[(size_t)l.moe_slot];
                    ran_sm120 = ncx::sm120::launch_routed_experts(
                        dm.c1, dm.c2,
                        d_sm120_w1_ptrs + (size_t)l.moe_slot * NEXP,
                        d_sm120_w2_ptrs + (size_t)l.moe_slot * NEXP,
                        layer_zs, d_topk_ids, d_topk_wts, d_latent, T, d_zroute, st);
                }
                if (!ran_sm120) {
                    if (record_hist && T > 8) {
                        // E9: wide verify chunks non-v3 routed experts in <= 8-token slices for 0-ULP parity with T = 1.
                        for (int t0 = 0; t0 < T; t0 += 8) {
                            const int tb = std::min(8, T - t0);
                            ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP,
                                                       d_topk_ids + (size_t)t0 * TOPK,
                                                       d_topk_wts + (size_t)t0 * TOPK,
                                                       d_latent + (size_t)t0 * LAT,
                                                       tb, TOPK, CLAMP, d_e8p, xs,
                                                       d_zroute + (size_t)t0 * LAT, st);
                        }
                    } else {
                        ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                                   d_zroute, st);
                    }
                }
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
            const bool fpq = (!ffn_in_ready && hip_xq != nullptr && hip_xsc != nullptr);
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr, nullptr, fpq ? hip_xq : nullptr, fpq ? hip_xsc : nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter, fpq);
            const bool fuse_dact = ((T <= 8 || record_hist) && !l.d_w2.bf && !sub_cb);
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
            const bool fpq = (!ffn_in_ready && hip_xq != nullptr && hip_xsc != nullptr);
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr, nullptr, fpq ? hip_xq : nullptr, fpq ? hip_xsc : nullptr);
            if (!(dbgp & 8)) qlin(l.sh_w1, d_ffn_in, T, d_shared_inter, fpq);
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
#if defined(STRATA_USE_HIP)
                static const bool fuse_norm_up = !std::getenv("NCX_FUSE_NORM_UP") || std::atoi(std::getenv("NCX_FUSE_NORM_UP")) != 0;
                if (fuse_norm_up && !l.up_q.is_iq() && l.up != nullptr && T <= 8 && LAT == 768) {
                    nc_rmsnorm_up_fused_m(d_zroute, l.latent_norm, l.up, d_routed_out, T, H, EPS, st);
                } else
#endif
                {
                    nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                    if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, T, d_routed_out);
                    else bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
                }
                pmark("moe_norm_up");
            }
            if (peer) {
                peer->finish(l.moe_slot, T, d_topk_ids, d_topk_wts, xs, d_zroute, st);
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, T, d_routed_out);
                else bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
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
    auto run_layer_tp2 = [&](Layer& l) {
#if !defined(STRATA_USE_HIP)
        if (l.ffn == 2) {
            // 1. ShortcutMoE routed branch (PRE-mixer d_streams, disjoint EP-2 ~5 experts/GPU)
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, pack.is_gguf, nullptr);
            bf16_linear(d_shortcut, l.gate, d_router, T, NEXP, H);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, T, d_latent);
            else bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
            if (tier.full) {
                if (record_hist && T > 8) {
                    for (int t0 = 0; t0 < T; t0 += 8) {
                        const int tb = std::min(8, T - t0);
                        ncx::launch_expert_prep(d_latent + (size_t)t0 * LAT, tb, xs, st);
                        ncx::set_expert_rows(tb);
                        ncx::launch_expert_pairs(d_exp + (size_t)l.moe_slot * NEXP,
                                                 d_topk_ids + (size_t)t0 * TOPK, nullptr, tb * TOPK, TOPK, CLAMP, d_e8p, xs, st);
                        ncx::Tp2Comm::launch_expert_partial_sum(d_exp + (size_t)l.moe_slot * NEXP,
                                                                d_topk_ids + (size_t)t0 * TOPK,
                                                                d_topk_wts + (size_t)t0 * TOPK,
                                                                xs.y, d_tp_part_z + (size_t)t0 * LAT, tb, TOPK, st);
                    }
                } else {
                    ncx::launch_expert_prep(d_latent, T, xs, st);
                    ncx::set_expert_rows(T);
                    ncx::launch_expert_pairs(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, T * TOPK, TOPK, CLAMP, d_e8p, xs, st);
                    ncx::Tp2Comm::launch_expert_partial_sum(d_exp + (size_t)l.moe_slot * NEXP,
                                                            d_topk_ids, d_topk_wts, xs.y, d_tp_part_z, T, TOPK, st);
                }
            } else {
                run_moe_pool(l, T, 0);
                ncx::Tp2Comm::launch_expert_partial_sum_own(d_tp_own + (size_t)l.moe_slot * NEXP, (uint8_t)tp_rank,
                                                            d_topk_ids, d_topk_wts, xs.y, d_tp_part_z, T, TOPK, st);
            }
            // 2. Mixer branch (PRE-mixer d_streams, sharded 12 GDP heads or 8 DSA heads -> FP32 partial)
            if (l.mixer != 0) {
                nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
                if (l.mixer == 1) {
                    run_gdp(l, T, /*skip_wo=*/true);
                    qlin_f32(l.gdp.wo, d_gdp_onorm, T, d_tp_part_mix);
                } else {
                    run_dsa(l.dsa, pos, T, /*skip_wo=*/true);
                    qlin_f32(l.dsa.wo, d_dsa_o, T, d_tp_part_mix);
                }
                // 3. FUSED AllReduce #1: mixer [T, 3072] + routed experts [T, 768] in ONE handshake!
                tp_comm->allreduce_f32_dual_to_bf16(tp_rank, d_tp_part_mix, d_mixer, H, d_tp_part_z, d_zroute, LAT, T, st);
                nc_wide_write(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
            } else {
                tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_z, d_zroute, T, LAT, st);
            }
            // 4. Shared expert (sharded 2048 -> FP32 partial) + Routed Up (replicated on both GPUs)
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
            qlin_act_f32(l.sh_w2, d_shared_inter, T, d_tp_part_ffn);
            moe_tail(l, false);
            // 5. AllReduce #2: shared expert [T, 3072] -> BF16, then combined wide write
            tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_ffn, d_shared_out, T, H, st);
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
            return;
        }
        // Dense FFN (l.ffn == 1) or mixer-only layer (l.ffn == 0)
        if (l.mixer != 0) {
            nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
            if (l.mixer == 1) {
                run_gdp(l, T, /*skip_wo=*/true);
                qlin_f32(l.gdp.wo, d_gdp_onorm, T, d_tp_part_mix);
            } else {
                run_dsa(l.dsa, pos, T, /*skip_wo=*/true);
                qlin_f32(l.dsa.wo, d_dsa_o, T, d_tp_part_mix);
            }
            tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_mix, d_mixer, T, H, st);
            nc_wide_write(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
        }
        if (l.ffn == 1) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter);
            qlin_act_f32(l.d_w2, d_dense_inter, T, d_tp_part_ffn);
            tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_ffn, d_ffn_out, T, H, st);
            nc_wide_write(d_streams, d_ffn_out, nullptr, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
        }
#else
        (void)l;
#endif
    };
    // T <= graph_max_t decode (and E9 wide verify checkpoints T = 16, 24, 32) in FULL, direct-mapped pinned RAM, or Task 15 OverlappedMoe mode:
    // position-independent runs of layers (everything except DSA layers, whose kernels take KV position) are captured once as graphs and replayed.
    const bool graphs = use_graph && acfg.graphs && (T <= acfg.graph_max_t || (record_hist && (T == 16 || T == 24 || T == 32))) && (tier.full || direct_pin_ok || sm120_overlap_ok) && (!peer || peer->use_direct(T)) && (!tp_on() || (tier.full && T <= 32)) && taps_dir.empty() && !prof;
    auto layer_graph_ok = [&](const Layer& ly) -> bool {
        if (ly.mixer == 2) return false;
        if (tier.full || direct_pin_ok) return true;
        return sm120_overlap_ok && (ly.ffn != 2 || ncx::sm120::overlap_supports_layer(ly.moe_slot));
    };
    const int nl = stage_end();
    for (int i = stage_lb; i < nl;) {
        if (graphs && layer_graph_ok(L[(size_t)i])) {
            int j = i;
            while (j < nl && layer_graph_ok(L[(size_t)j])) ++j;
            const uint64_t key = (((uint64_t)i * 1000 + (uint64_t)j) * 128 + (uint64_t)T * 2 + (record_hist ? 1u : 0u)) | (sm120_overlap_ok ? (1ull << 61) : 0ull);
            cudaGraphExec_t ge = nullptr;
            for (auto& g : seg_graphs) if (g.first == key) ge = g.second;
            if (!ge) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = i; k < j; ++k) {
                    if (tp_on()) run_layer_tp2(L[(size_t)k]);
                    else run_layer(L[(size_t)k]);
                }
                if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(key, ge);
            }
            if (sm120_overlap_ok) ncx::sm120::overlap_wake_all();
            CK(cudaGraphLaunch(ge, st));
            if (tp_on()) (void)cudaStreamQuery(st);  // Windows WDDM flush so both GPUs meet concurrently
            if (use_wstep) pw = pending_after(L[(size_t)(j - 1)]);
            bi += j - i;
            i = j;
            continue;
        }
#if defined(STRATA_USE_HIP)
        static const bool dsa_moe_graph_on = std::getenv("NCX_DSA_MOE_GRAPH") && std::atoi(std::getenv("NCX_DSA_MOE_GRAPH")) != 0;
        if (graphs && dsa_moe_graph_on && !peer && !acfg.shortcut_overlap && !use_pf && !fuse_decode_ok(T) && dbgp == 0 && !tap_cb && !sub_cb &&
            L[(size_t)i].mixer == 2 && L[(size_t)i].ffn == 2) {
            Layer& dl = L[(size_t)i];
            const uint64_t kpre = (1ull << 62) | ((uint64_t)i * 64 + (uint64_t)T * 2 + (record_hist ? 1u : 0u));
            const uint64_t kpost = (2ull << 62) | ((uint64_t)i * 64 + (uint64_t)T * 2 + (record_hist ? 1u : 0u));
            cudaGraphExec_t ge_pre = nullptr, ge_post = nullptr;
            for (auto& g : seg_graphs) {
                if (g.first == kpre) ge_pre = g.second;
                else if (g.first == kpost) ge_post = g.second;
            }
            if (!ge_pre) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                if (use_wstep) {
                    flush_wstep(dl.sc_read, dl.sc_norm, d_shortcut, dl.a_read, dl.attn_norm, d_normed);
                } else {
                    nc_wide_read_rmsnorm(d_streams, dl.sc_read, dl.sc_norm, d_shortcut, T, H, R, EPS, st, pack.is_gguf, nullptr);
                    nc_wide_read_rmsnorm(d_streams, dl.a_read, dl.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
                }
                bf16_linear(d_shortcut, dl.gate, d_router, T, NEXP, H);
                nc_moe_router_topk(d_router, dl.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
                if (dl.down_q.is_iq()) qlin(dl.down_q, d_shortcut, T, d_latent);
                else bf16_linear(d_shortcut, dl.down, d_latent, T, LAT, H);
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
                if (!(dbg_skip & 1)) {
                    if (pack.is_gguf) {
                        const auto& dm = h_tab_meta[(size_t)dl.moe_slot * NEXP];
                        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
                    }
                    ncx::launch_routed_experts(d_exp + (size_t)dl.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                               d_zroute, st);
                }
                moe_tail(dl, false);
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge_pre, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(kpre, ge_pre);
            }
            CK(cudaGraphLaunch(ge_pre, st));
            pw = {};
            run_dsa(dl.dsa, pos, T, true);
            if (!ge_post) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                if (use_wstep) {
                    qlin(dl.dsa.wo, d_dsa_o, T, d_mixer);
                    ncx::launch_wide_step(d_streams, d_mixer, nullptr, dl.a_write, dl.a_ret, MAX_FORGET,
                                          dl.f_read, dl.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr, T, H, EPS, st, pack.is_gguf);
                } else {
                    qlin_write(dl.dsa.wo, d_dsa_o, T, false, dl.a_write, dl.a_ret, d_mixer, nullptr);
                    nc_wide_read_rmsnorm(d_streams, dl.f_read, dl.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
                }
                qlin(dl.sh_w1, d_ffn_in, T, d_shared_inter);
                if (use_wstep) {
                    qlin_act(dl.sh_w2, d_shared_inter, T, d_shared_out);
                } else {
                    qlin_write(dl.sh_w2, d_shared_inter, T, true, dl.f_write, dl.f_ret, d_shared_out, d_routed_out);
                }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge_post, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(kpost, ge_post);
            }
            CK(cudaGraphLaunch(ge_post, st));
            if (use_wstep) pw = {d_routed_out, d_shared_out, dl.f_write, dl.f_ret};
            ++bi;
            ++i;
            continue;
        }
#endif
        if (tp_on()) {
            run_layer_tp2(L[(size_t)i]);
            (void)cudaStreamQuery(st);
        } else {
            run_layer(L[(size_t)i]);
        }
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
    if (split_on()) {
        if (use_wstep) flush_wstep(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);  // the streams must be complete before they leave this GPU
        if (!nxt) { pos += T; return; }
        if (split_handoff(T)) return;
        nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, pack.is_gguf, nullptr);
    } else if (use_wstep) flush_wstep(readout, final_norm, d_final_h, nullptr, nullptr, nullptr);
    else nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, pack.is_gguf, nullptr);
    pmark("lastnorm");
    pflush();
    pos += T;
#if !defined(STRATA_USE_HIP)
    if (tp_on()) {
        (void)cudaStreamQuery(st);
        if (tp_rank == 0 && tp_peer) {
            tp_drain();
            if (tp_comm && !tp_comm->healthy()) {
                std::fprintf(stderr, "[ncx-tp2] FATAL: AllReduce watchdog timeout detected\n");
                std::exit(5);
            }
        }
    }
#endif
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

// Layer split, front stage, after its blocks: the streams go to the next stage through pinned host memory and come back for the final norm. In a pipelined
// prefill (pipe_next) nothing comes back: the next stage reads this chunk while this stage reads the following one. Returns true in that case.
bool Engine::split_handoff(int T) {
    const size_t nb = (size_t)T * R * H * 4;
    const bool back = !pipe_next, hist = record_hist;
    float* h = h_hand[hand_b];
    uint16_t* fin = pipe_next ? h_fin[hand_b] : nullptr;
    hand_b ^= 1;
    CK(cudaMemcpyAsync(h, d_streams, nb, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    split_drain();  // at most one chunk is under way: the next stage has finished the previous one, so the other buffer is free again
    fin_rows = fin_under_way;
    if (fin_rows) CK(cudaMemcpyAsync(d_fin, h_fin[hand_b], (size_t)fin_rows * H * 2, cudaMemcpyHostToDevice, st));
    fin_under_way = fin ? T : 0;
    nxt_job = nxt_w->submit([this, T, h, back, fin, hist] {
        nxt->record_hist = hist;  // a verify window: every stage keeps what gdp_commit needs
        nxt->split_run_stage(T, h, back, fin);
        nxt->record_hist = false;
    });
    if (!back) { pos += T; return true; }
    split_drain();
    CK(cudaMemcpyAsync(d_streams, h, nb, cudaMemcpyHostToDevice, st));
    return false;
}

// Layer split, next stage, on its thread: the streams in, this stage's blocks, the streams out.
void Engine::split_run_stage(int T, float* h, bool back, uint16_t* fin) {
    const size_t nb = (size_t)T * R * H * 4;
    CK(cudaMemcpyAsync(d_streams, h, nb, cudaMemcpyHostToDevice, st));
    forward(nullptr, T);
    if (back) CK(cudaMemcpyAsync(h, d_streams, nb, cudaMemcpyDeviceToHost, st));
    if (fin) {
        nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, false, nullptr);
        CK(cudaMemcpyAsync(fin, d_final_h, (size_t)T * H * 2, cudaMemcpyDeviceToHost, st));
    }
    CK(cudaStreamSynchronize(st));
}

// Layer split, after a verify window: the next stage keeps the first `rows` rows too (its next job sees the committed state).
void Engine::split_commit(int rows, int new_pos) {
    Engine* n = nxt;
    nxt_job = nxt_w->submit([n, rows, new_pos] {
        ncx::launch_gdp_commit(n->mtp.d_gdp_commit, n->mtp.n_gdp_commit, rows, GDP_HEADS, -1e30f, n->st);
        n->pos = new_pos;
    });
}

// TP=2 Rank 1 worker forward: runs on dev1 via tp_w thread concurrently with Rank 0
void Engine::forward_tp2_worker(const int* ids, int T, bool hist) {
    record_hist = hist;
    forward(ids, T);
    record_hist = false;
    (void)cudaStreamQuery(st);
}

// TP=2 speculative verify commit: Rank 1 commits its 12 GDP heads in lockstep with Rank 0
void Engine::tp_commit(int rows, int new_pos) {
    if (!tp_peer) return;
    tp_drain();
    Engine* p = tp_peer;
    tp_job = tp_w->submit([p, rows, new_pos] {
        ncx::launch_gdp_commit(p->mtp.d_gdp_commit, p->mtp.n_gdp_commit, rows, p->gdp_heads(), -1e30f, p->st);
        p->pos = new_pos;
        (void)cudaStreamQuery(p->st);
    });
}

// logits of final-hidden rows [row0, row0+n) -> d_logits [n, VOCAB]
void Engine::logits(int row0, int n) {
    static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
    if ((dbg_skip & 2) && n == 1) return;
#if !defined(STRATA_USE_HIP)
    if (tp_on() && tp_rank == 0 && tp_peer && tp_comm) {
        const int n0 = VOCAB / 2;
        const int n1 = VOCAB - n0;
        const bool use_p2p = tp_comm->is_p2p();
        const int chunk_cap = std::max(1, std::min(logit_rows, 16));
        for (int o = 0; o < n; o += chunk_cap) {
            const int m = std::min(chunk_cap, n - o);
            const int rbase = row0 + o;
            float* dst_full = d_logits + (size_t)o * VOCAB;
            tp_drain();
            Engine* p = tp_peer;
            tp_job = tp_w->submit([p, rbase, m, n1, use_p2p] {
                p->qlin_f32(p->lm_head, p->d_final_h + (size_t)rbase * H, m, p->d_logits);
                if (!use_p2p) {
                    const size_t need = (size_t)m * (size_t)n1;
                    if (need > p->h_tp_logits_cap) {
                        if (p->h_tp_logits) cudaFreeHost(p->h_tp_logits);
                        p->h_tp_logits_cap = (size_t)16 * (size_t)n1;
                        CK(cudaHostAlloc((void**)&p->h_tp_logits, p->h_tp_logits_cap * sizeof(float), cudaHostAllocPortable));
                    }
                    CK(cudaMemcpyAsync(p->h_tp_logits, p->d_logits, need * sizeof(float), cudaMemcpyDeviceToHost, p->st));
                }
                CK(cudaEventRecord(p->ev_tp_head, p->st));
                (void)cudaStreamQuery(p->st);
            });
            qlin_f32(lm_head_lo, d_final_h + (size_t)rbase * H, m, dst_full);
            for (int r = m - 1; r >= 1; --r) {
                CK(cudaMemcpyAsync(dst_full + (size_t)r * VOCAB, dst_full + (size_t)r * n0,
                                   (size_t)n0 * sizeof(float), cudaMemcpyDeviceToDevice, st));
            }
            tp_drain();
            CK(cudaStreamWaitEvent(st, p->ev_tp_head, 0));
            const size_t hi_rb = (size_t)n1 * sizeof(float);
            if (use_p2p) {
                for (int r = 0; r < m; ++r) {
                    CK(cudaMemcpyPeerAsync(dst_full + (size_t)r * VOCAB + n0, dev,
                                           p->d_logits + (size_t)r * n1, p->dev, hi_rb, st));
                }
            } else {
                for (int r = 0; r < m; ++r) {
                    CK(cudaMemcpyAsync(dst_full + (size_t)r * VOCAB + n0,
                                       p->h_tp_logits + (size_t)r * n1, hi_rb, cudaMemcpyHostToDevice, st));
                }
            }
            tp_comm->note_head_split_call();
        }
        return;
    }
    if (peer && peer->head_split_on() && n >= 1 && n <= ncx::PeerExperts::kHeadMaxM) {
        const bf16* x = d_final_h + (size_t)row0 * H;
        peer->head_launch(x, n, /*do_argmax=*/false, st);
        qlin_f32(lm_head_lo, x, n, d_logits);
        peer->head_finish_logits(n, d_logits, VOCAB, st);
        if (peer_head_check_rem > 0) {
            --peer_head_check_rem;
            std::vector<float> h_split((size_t)n * VOCAB), h_ref((size_t)n * VOCAB);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_split.data(), d_logits, h_split.size() * 4, cudaMemcpyDeviceToHost));
            qlin_f32(lm_head, x, n, d_logits);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_ref.data(), d_logits, h_ref.size() * 4, cudaMemcpyDeviceToHost));
            float max_diff = 0.f;
            bool am_ok = true;
            for (int r = 0; r < n; ++r) {
                int a0 = 0, a1 = 0;
                for (int j = 0; j < VOCAB; ++j) {
                    const float vs = h_split[(size_t)r * VOCAB + j];
                    const float vr = h_ref[(size_t)r * VOCAB + j];
                    const float d = std::fabs(vs - vr);
                    if (d > max_diff) max_diff = d;
                    if (vs > h_split[(size_t)r * VOCAB + a0]) a0 = j;
                    if (vr > h_ref[(size_t)r * VOCAB + a1]) a1 = j;
                }
                if (a0 != a1) am_ok = false;
            }
            CK(cudaMemcpy(d_logits, h_split.data(), h_split.size() * 4, cudaMemcpyHostToDevice));
            std::fprintf(stderr, "[ncx] peer-head-split check (logits n=%d): max_abs_diff=%.6g argmax_match=%s\n",
                         n, max_diff, am_ok ? "OK" : "MISMATCH");
        }
        return;
    }
#endif
    qlin_f32(lm_head, d_final_h + (size_t)row0 * H, n, d_logits);
#if !defined(STRATA_USE_HIP)
    if (head_choice.active) {
        float* input = head_loras.input_buffer(n);
        if (input) nc_bf16_to_f32(d_final_h + (size_t)row0 * H, input, n * H, st);
        if (!head_loras.apply(head_choice, input, n, d_logits, cb)) {
            std::fprintf(stderr, "ncx: output LoRA projection failed\n");
            std::exit(2);
        }
    }
#endif
}
void Engine::logits_argmax(int row0, int n, int* out) {
    if (!d_amax_id) { d_amax_id = dalloc<int32_t>(64); d_amax_val = dalloc<float>(64); }
#if !defined(STRATA_USE_HIP)
    if (tp_on() && tp_rank == 0 && tp_peer && tp_comm) {
        const int n0 = VOCAB / 2;
        const int n1 = VOCAB - n0;
        const int chunk_cap = std::max(1, std::min(logit_rows, 16));
        for (int o = 0; o < n; o += chunk_cap) {
            const int m = std::min(chunk_cap, n - o);
            const int rbase = row0 + o;
            tp_drain();
            Engine* p = tp_peer;
            tp_job = tp_w->submit([p, rbase, m, n1] {
                if (p->lm_head.is_iq() && !p->lm_head.bf && m > 8) {
                    ncx::launch_gemv_iq_f32(p->lm_head.code, p->lm_head.raw, p->d_final_h + (size_t)rbase * H, m, p->lm_head.N, p->lm_head.K, p->d_logits, p->st);
                } else {
                    p->qlin_f32(p->lm_head, p->d_final_h + (size_t)rbase * H, m, p->d_logits);
                }
                for (int i = 0; i < m; ++i) {
                    nc_argmax_f32(p->d_logits + (size_t)i * n1, n1, p->d_amax_id + i, p->d_amax_val + i, p->st);
                }
                CK(cudaMemcpyAsync(p->h_tp_amax_id, p->d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, p->st));
                CK(cudaMemcpyAsync(p->h_tp_amax_val, p->d_amax_val, (size_t)m * 4, cudaMemcpyDeviceToHost, p->st));
                CK(cudaStreamSynchronize(p->st));
            });
            const bf16* x = d_final_h + (size_t)rbase * H;
            if (lm_head_lo.is_iq() && !lm_head_lo.bf && m > 8) {
                ncx::launch_gemv_iq_f32(lm_head_lo.code, lm_head_lo.raw, x, m, lm_head_lo.N, lm_head_lo.K, d_logits, st);
            } else {
                qlin_f32(lm_head_lo, x, m, d_logits);
            }
            for (int i = 0; i < m; ++i) {
                nc_argmax_f32(d_logits + (size_t)i * n0, n0, d_amax_id + i, d_amax_val + i, st);
            }
            int32_t id0[16] = {};
            float val0[16] = {};
            CK(cudaMemcpyAsync(id0, d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(val0, d_amax_val, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            tp_drain();
            for (int i = 0; i < m; ++i) {
                const int id1 = (int)p->h_tp_amax_id[i] + n0;
                const float v1 = p->h_tp_amax_val[i];
                out[o + i] = (v1 > val0[i]) ? id1 : (int)id0[i];
            }
            tp_comm->note_head_split_call();
        }
        return;
    }
    if (peer && peer->head_split_on()) {
        const int chunk_cap = std::max(1, std::min(std::min(logit_rows, 16), ncx::PeerExperts::kHeadMaxM));
        const int n0 = peer->head_n_start();
        for (int o = 0; o < n; o += chunk_cap) {
            const int m = std::min(chunk_cap, n - o);
            const bf16* x = d_final_h + (size_t)(row0 + o) * H;
            peer->head_launch(x, m, /*do_argmax=*/true, st);
            if (lm_head_lo.is_iq() && !lm_head_lo.bf && m > 8) {
                ncx::launch_gemv_iq_f32(lm_head_lo.code, lm_head_lo.raw, x, m, lm_head_lo.N, lm_head_lo.K, d_logits, st);
            } else {
                qlin_f32(lm_head_lo, x, m, d_logits);
            }
            for (int i = 0; i < m; ++i) {
                nc_argmax_f32(d_logits + (size_t)i * n0, n0, d_amax_id + i, d_amax_val + i, st);
            }
            int32_t id0[16] = {}, id1[16] = {};
            float val0[16] = {}, val1[16] = {};
            CK(cudaMemcpyAsync(id0, d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(val0, d_amax_val, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            peer->head_finish_argmax(m, id1, val1);
            for (int i = 0; i < m; ++i) {
                out[o + i] = (val1[i] > val0[i]) ? (int)id1[i] : (int)id0[i];
            }
            if (peer_head_check_rem > 0) {
                --peer_head_check_rem;
                qlin_f32(lm_head, x, m, d_logits);
                int ref_out[16] = {};
                argmax_rows(m, ref_out);
                bool ok = true;
                for (int i = 0; i < m; ++i) if (ref_out[i] != out[o + i]) ok = false;
                std::fprintf(stderr, "[ncx] peer-head-split check (argmax m=%d): %s\n", m, ok ? "OK (0 diff)" : "MISMATCH");
            }
        }
        return;
    }
    const int chunk_cap = (lm_head.is_iq() && !lm_head.bf) ? std::max(1, std::min(logit_rows, 16)) : std::max(1, std::min(logit_rows, 8));
#else
    const int chunk_cap = std::max(1, std::min(logit_rows, 8));
#endif
    for (int o = 0; o < n; o += chunk_cap) {
        const int m = std::min(chunk_cap, n - o);
#if defined(STRATA_USE_HIP)
        if (lm_head.is_iq() && m >= 1 && m <= 8 &&
            ncx::launch_gemv_iq_argmax_hip(lm_head.code, lm_head.raw, d_final_h + (size_t)(row0 + o) * H, m, lm_head.N, lm_head.K, d_logits, d_amax_id, d_amax_val, st)) {
            int32_t r[8] = {};
            CK(cudaMemcpyAsync(r, d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            for (int i = 0; i < m; ++i) out[o + i] = (int)r[i];
            continue;
        }
#elif !defined(STRATA_USE_HIP)
        if (!head_choice.active && lm_head.is_iq() && !lm_head.bf && m > 8) {
            ncx::launch_gemv_iq_f32(lm_head.code, lm_head.raw, d_final_h + (size_t)(row0 + o) * H, m, lm_head.N, lm_head.K, d_logits, st);
            argmax_rows(m, out + o);
            continue;
        }
#endif
        logits(row0 + o, m);
        argmax_rows(m, out + o);
    }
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

// ---------------------------------------------------------------------------------------------
void top64(const float* row, int* ids, float* vals, float* lse) {
    static thread_local std::vector<int> idx;
    idx.resize(VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::sort(idx.begin(), idx.begin() + 64, [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (int i = 0; i < 64; ++i) { ids[i] = idx[i]; vals[i] = row[idx[i]]; }
    double m = vals[0], s = 0;
    for (int i = 0; i < VOCAB; ++i) s += std::exp((double)row[i] - m);
    *lse = (float)(m + std::log(s));
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

// --info FILE [--kv]: what the pack is (section sizes, experts); --kv adds the manifest JSON (Section 0)
int cmd_info(const std::string& model, bool kv) {
    ncx::Pack p;
    std::string err;
    if (model.empty() || !p.open(model, err)) { std::fprintf(stderr, "info: %s\n", err.empty() ? "no pack given (--info FILE)" : err.c_str()); return 1; }
    std::printf("file:        %s\nformat:      NemoChonk .strata v3.1 (profile %u)\nsize:        %.2f GiB\n", model.c_str(), (unsigned)p.profile, p.size / 1073741824.0);
    for (int s = 0; s < 6; ++s) std::printf("section %d:   %.3f GiB\n", s, p.sec_len[s] / 1073741824.0);
    std::printf("tensors:     %zu\nmoe layers:  %zu\nexperts:     %d per layer (%zu slabs)\n", p.tensors.size(), p.moe_ids.size(), p.n_experts, p.experts.size());
    if (kv) std::printf("%s\n", p.manifest_text.c_str());
    return 0;
}

int cmd_s5check(const std::string& model) {
    ncx::Pack pk;
    std::string err;
    if (!pk.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    CK(cudaSetDevice(0));
    uint8_t* d_e8p = nullptr;
    CK(cudaMalloc(&d_e8p, 2048));
    if (pk.have_e8p) CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
    if (pk.s5.empty()) { std::printf("no Section 5 records\n"); return 1; }
    const float* x = (const float*)(pk.s5_blob + pk.s5_x_off);
    int bad = 0;
    for (auto& r : pk.s5) {
        const int n = r.n_elems;
        uint8_t* d_enc = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_enc, r.enc_bytes));
        CK(cudaMalloc(&d_out, (size_t)n * 4));
        CK(cudaMemcpy(d_enc, pk.s5_blob + r.enc_off, r.enc_bytes, cudaMemcpyHostToDevice));
        ncx::launch_decode_f32(r.code_id, d_enc, 1, n, false, d_e8p, d_out, 0);
        std::vector<float> dec((size_t)n);
        CK(cudaMemcpy(dec.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost));
        const uint16_t* ref16 = (const uint16_t*)(pk.s5_blob + r.dec_off);
        double maxd = 0, maxref = 0;
        for (int i = 0; i < n; ++i) {
            // fp16 -> float
            uint16_t h = ref16[i];
            uint32_t sgn = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, bits;
            if (e == 0) { float f = std::ldexp((float)m, -24); std::memcpy(&bits, &f, 4); bits |= sgn; }
            else bits = sgn | ((e + 112) << 23) | (m << 13);
            float rf;
            std::memcpy(&rf, &bits, 4);
            maxd = std::max(maxd, (double)std::fabs(rf - dec[(size_t)i]));
            maxref = std::max(maxref, (double)std::fabs(rf));
        }
        double dot = 0, doth = 0;
        std::vector<float> xh(x, x + n);
        for (int cb2 = 0; cb2 < n; cb2 += 128) {
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = 0; j < len; ++j) {
                        float u = xh[cb2 + i + j], v = xh[cb2 + i + j + len];
                        xh[cb2 + i + j] = u + v;
                        xh[cb2 + i + j + len] = u - v;
                    }
            for (int i = 0; i < 128; ++i) xh[cb2 + i] *= 0.08838834764831845f;
        }
        for (int i = 0; i < n; ++i) { dot += (double)dec[(size_t)i] * x[i]; doth += (double)dec[(size_t)i] * xh[(size_t)i]; }
        const bool ok = maxd <= 2e-3 * std::max(1.0, maxref) && std::fabs(dot - r.dot_f32) < 5e-3 && std::fabs(doth - r.dot_fwht) < 5e-3;
        std::printf("%-7s code=%d n=%d max|dec-ref16|=%.3e (max|ref|=%.3f) dot=%.5f (want %.5f) dot_fwht=%.5f (want %.5f) %s\n", r.code.c_str(),
                    r.code_id, n, maxd, maxref, dot, r.dot_f32, doth, r.dot_fwht, ok ? "OK" : "MISMATCH");
        if (!ok) ++bad;
        cudaFree(d_enc);
        cudaFree(d_out);
    }
    std::printf("s5check: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

}  // namespace

