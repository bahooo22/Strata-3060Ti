// ncx: ncx_main_experts_setup.cuh - part 04 of the ncx_main split. Engine::alloc_row_scratch, setup_experts
                g.wo = up_q_col_slice(p + "attention.wo.weight", H, DG, (int64_t)tp_rank * dg_l, dg_l);
                if (tp_on()) {
                    std::vector<std::pair<int64_t, int64_t>> crgs = {
                        {(int64_t)tp_rank * dq_l, dq_l},
                        {(int64_t)DQ + (int64_t)tp_rank * dk_l, dk_l},
                        {(int64_t)(DQ + DK) + (int64_t)tp_rank * dv_l, dv_l},
                    };
                    g.conv_w = up_bf16_row_slices(p + "attention.w_conv1d.weight", DQ + DK + DV, 4, crgs);
                } else {
                    g.conv_w = up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4);
                }
                g.A_log = up_f32_slice(p + "attention.decay.A_log", GDP_HEADS, (int64_t)tp_rank * gh_l, gh_l);
                g.dt_bias = up_f32_slice(p + "attention.decay.dt_bias", GDP_HEADS, (int64_t)tp_rank * gh_l, gh_l);
                g.o_norm = up_bf16_slice(p + "attention.o_norm.weight", DG, 1, (int64_t)tp_rank * dg_l, dg_l);
                g.q_conv = dalloc<bf16>((size_t)dq_l * 3 * batch_slots, &bytes_state);
                g.k_conv = dalloc<bf16>((size_t)dk_l * 3 * batch_slots, &bytes_state);
                g.v_conv = dalloc<bf16>((size_t)dv_l * 3 * batch_slots, &bytes_state);
                g.ssm = dalloc<float>((size_t)gh_l * GDP_V * GDP_QK * batch_slots, &bytes_state);
            } else {
                l.mixer = 2;
                Dsa& d = l.dsa;
                const int ah_l = att_heads();
                d.wq = up_q_row_slice(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H, (int64_t)tp_rank * ah_l * ATT_HD, (int64_t)ah_l * ATT_HD);
                d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
                d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
                d.wo = up_q_col_slice(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD, (int64_t)tp_rank * ah_l * ATT_HD, (int64_t)ah_l * ATT_HD);
                d.qn_w = up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H);
                d.qn_b = up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H);
                d.idx_wq_b = up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
                d.idx_wk = up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H);
                d.kn_w = up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD);
                d.kn_b = up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD);
                d.idx_wp = up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H);
                const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
                const bool use_planar = sm120_kv_planar && (kv_type == NcKvType::Q8_0 || kv_type == NcKvType::FP8);
                const size_t planar_code_bpt = ATT_HD;  // 256 bytes/tok (int8 or fp8)
                const size_t planar_scale_bpt = (kv_type == NcKvType::FP8) ? sizeof(float) : (size_t)(ATT_HD / 32) * 2u;  // 4 or 16 B/tok
                if (kv_stream_on) {
                    if (!d.kv_stream.init(max_ctx, kv_resident_cells, kv_rb, &bytes_state, &kv_stream_host_bytes,
                                          kv_ssd_spill_on ? kv_ram_cells : -1)) {
                        // Graceful non-fatal fallback if host pinning or SSD spill init fails mid-load
                        std::fprintf(stderr, "[ncx] streamed DSA KV: host/SSD allocation failed; falling back to VRAM KV\n");
                        for (auto& prev_l : L) if (prev_l.mixer == 2) prev_l.dsa.kv_stream.release();
                        kv_stream_on = false;
                        kv_ssd_spill_on = false;
                        kv_resident_cells = 0;
                        kv_ram_cells = 0;
                        kv_stream_host_bytes = 0;
                        kv_stage.release();
                        kv_ssd_stage.release();
                        for (auto& prev_l : L) {
                            if (prev_l.mixer == 2) {
                                prev_l.dsa.kc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                                prev_l.dsa.vc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                                prev_l.dsa.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                            }
                        }
                        d.kc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                        d.vc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                        d.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                    } else {
                        d.kc = d.kv_stream.d_kc_host;
                        d.vc = d.kv_stream.d_vc_host;
                        d.ikc = (bf16*)d.kv_stream.d_ikc_host;
                    }
                } else if (kv_elastic) {
                    if (use_planar) {
                        d.kc = kv_arena.add(planar_code_bpt);
                        d.vc = kv_arena.add(planar_code_bpt);
                        d.ks = kv_arena.add(planar_scale_bpt);
                        d.vs = kv_arena.add(planar_scale_bpt);
                    } else {
                        d.kc = kv_arena.add(kv_rb);
                        d.vc = kv_arena.add(kv_rb);
                    }
                    d.ikc = (bf16*)kv_arena.add((size_t)IDX_HD * 2);
                    if (sm120_idx_on) d.ikc_f16 = kv_arena.add((size_t)IDX_HD * 2);
                    if (!d.kc || !d.vc || !d.ikc || (use_planar && (!d.ks || !d.vs)) || (sm120_idx_on && !d.ikc_f16)) {
                        std::fprintf(stderr, "elastic KV: address reservation failed\n");
                        return false;
                    }
                } else {
                    if (use_planar) {
                        d.kc = kv_alloc_bytes((size_t)max_ctx * planar_code_bpt, planar_code_bpt, &bytes_state);
                        d.vc = kv_alloc_bytes((size_t)max_ctx * planar_code_bpt, planar_code_bpt, &bytes_state);
                        d.ks = kv_alloc_bytes((size_t)max_ctx * planar_scale_bpt, planar_scale_bpt, &bytes_state);
                        d.vs = kv_alloc_bytes((size_t)max_ctx * planar_scale_bpt, planar_scale_bpt, &bytes_state);
                    } else {
                        d.kc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                        d.vc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                    }
                    d.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                    if (sm120_idx_on) d.ikc_f16 = kv_alloc_bytes((size_t)max_ctx * IDX_HD * 2, (size_t)IDX_HD * 2, &bytes_state);
                }
            }
        }
        if (tensor(p + "ffn_norm.weight")) {
            l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
            l.f_read = up_f32(p + "ffn_connection.reader.read_logit", 3);
            l.f_write = up_f32(p + "ffn_connection.writer.write_logit", 3);
            l.f_ret = up_f32(p + "ffn_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "ffn.ffn.w1.weight")) {
                l.ffn = 1;
                l.d_w1 = up_q(p + "ffn.ffn.w1.weight", 12288, H);
                l.d_w2 = up_q(p + "ffn.ffn.w2.weight", H, 12288);
            } else {
                l.ffn = 2;
                l.moe_slot = moe_slot++;
                l.sc_read = up_f32(p + "shortcut_moe_reader.read_logit", 3);
                l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
                l.gate = up_bf16(p + "gate.weight", NEXP, H);
                l.router_bias = up_f32(p + "router_biases", NEXP);
#if defined(STRATA_USE_HIP)
                static const bool latent_q8 = !std::getenv("NCX_LATENT_Q8") || std::atoi(std::getenv("NCX_LATENT_Q8")) != 0;
                if (pack.is_gguf && latent_q8) {
                    l.down_q = up_q(p + "routed_expert_down_proj.weight", LAT, H);
                    l.up_q = up_q(p + "routed_expert_up_proj.weight", H, LAT);
                    if (!l.down_q.is_iq()) l.down = l.down_q.bf;
                    if (!l.up_q.is_iq()) l.up = l.up_q.bf;
                } else
#endif
                {
                    l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
                    l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
                }
                l.latent_norm = tensor(p + "routed_expert_norm.weight") ? up_bf16(p + "routed_expert_norm.weight", 1, LAT) : ones768;
                l.sh_w1 = up_q(p + "shared_experts.w1.weight", IDIM, H);
                l.sh_w2 = up_q(p + "shared_experts.w2.weight", H, IDIM);
            }
        }
        {   // L2 warm-up ranges (sp-trunk)
            auto addq = [&](const QLin& w) {
                if (w.q) { l.pf.emplace_back(w.q, (size_t)w.N * w.K); l.pf.emplace_back(w.sc, (size_t)w.N * w.K / 64 * 4); }
                else if (w.is_iq()) { l.pf.emplace_back(w.raw, (size_t)ncx::matrix_bytes(w.code, (uint64_t)w.N, (uint64_t)w.K)); }
                else if (w.code == ncx::C_S4_K) { l.pf.emplace_back(w.raw, (size_t)w.N * w.K / 2); l.pf.emplace_back(w.sd, (size_t)w.N * w.K / 256 * 2); l.pf.emplace_back(w.su, (size_t)w.N * w.K / 256 * 4); }
                else if (w.code == ncx::C_S3_K) { l.pf.emplace_back(w.raw, (size_t)w.N * w.K / 4); l.pf.emplace_back(w.hi, (size_t)w.N * w.K / 8); l.pf.emplace_back(w.sd, (size_t)w.N * w.K / 256 * 2); l.pf.emplace_back(w.su, (size_t)w.N * w.K / 256 * 4); }
                else if (w.code == ncx::C_MXFP4) { l.pf.emplace_back(w.raw, (size_t)w.N * w.K / 2); l.pf.emplace_back(w.hi, (size_t)w.N * w.K / 32); }
                else if (w.bf) l.pf.emplace_back(w.bf, (size_t)w.N * w.K * 2);
            };
            if (l.mixer == 1) {
                if (l.gdp.split_in) { for (int k = 0; k < 6; ++k) addq(l.gdp.w_in_parts[k]); }
                else addq(l.gdp.w_in);
                addq(l.gdp.wo);
            }
            if (l.mixer == 2) { addq(l.dsa.wq); addq(l.dsa.wo); }
            if (l.ffn == 1) { addq(l.d_w1); addq(l.d_w2); }
            if (l.ffn == 2) {
                addq(l.sh_w1); addq(l.sh_w2);
                l.pf.emplace_back(l.gate, (size_t)NEXP * H * 2);
                if (l.down_q.is_iq()) addq(l.down_q);
                else l.pf.emplace_back(l.down, (size_t)LAT * H * 2);
                if (l.up_q.is_iq()) addq(l.up_q);
                else l.pf.emplace_back(l.up, (size_t)H * LAT * 2);
            }
        }
        L.push_back(l);
    }
    if (moe_slot != (int)pack.moe_ids.size()) {
        std::fprintf(stderr, "moe layer count mismatch: found %d, manifest says %d\n", moe_slot, (int)pack.moe_ids.size());
        return false;
    }
    if (dense_staged || dense_fallback)
        std::fprintf(stderr, "[ncx] dense upload: staged=%zu fallback=%zu peak_scratch=%zu bytes\n",
                     dense_staged, dense_fallback, dense_peak);
    pack.release_sec1();
    double t1 = now_s();
    std::fprintf(stderr, "[ncx] trunk uploaded: %.2f GiB in %.1fs\n", bytes_trunk / 1073741824.0, t1 - t0);

    // ---------------- scratch ----------------
#if !defined(STRATA_USE_HIP)
    f16tc = Tmax > 8 && arch.sm >= 70 && arch.sm < 80 && !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
#endif
    {
        // Single aliased row-scratch allocation: eliminates ~50 separate cudaMalloc allocations + aliases GDP/DSA & shared/dense buffers.
        dmode = 1; arena_used = 0;
        alloc_row_scratch((size_t)Tmax);
        dmode = 0;
        const size_t row_bytes = arena_used + 256;
        d_row_buf = dalloc<uint8_t>(row_bytes);
        d_arena = d_row_buf;
        arena_cap = row_bytes;
        arena_used = 0;
        dmode = 2;
        alloc_row_scratch((size_t)Tmax);
        dmode = 0;
        d_arena = nullptr;
    }
    Tcap = Tmax;
    if (acfg.gdp_wy) {
        gdp_wy_bytes = nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
        CK(cudaMalloc(&d_gdp_wy, gdp_wy_bytes));
    } else {
        gdp_wy_bytes = 0;
        d_gdp_wy = nullptr;
    }
    if (!ncx::reserve_gdp_halo(std::max(Tmax, pp_max))) {
        std::fprintf(stderr, "ncx: gdp halo alloc failed\n");
        std::abort();
    }
    if (kv_stream_on && (kv_host_dma || kv_ssd_spill_on)) {
        const int stg_rows = std::max(Tmax, pp_max > 0 ? pp_max : Tmax);
        if (!kv_stage.init(stg_rows, nc_kv_row_bytes(ATT_HD, kv_type), &bytes_state)) {
            std::fprintf(stderr, "[ncx] streamed DSA KV: VRAM staging pool alloc failed; falling back to direct mapped stores\n");
            kv_host_dma = false;
        }
    }
    if (kv_stream_on && kv_ssd_spill_on) {
        if (!kv_ssd_stage.init(2048, nc_kv_row_bytes(ATT_HD, kv_type), &bytes_state, &kv_stream_host_bytes)) {
            std::fprintf(stderr, "[ncx] FATAL: E12 SSD staging pool allocation failed\n");
            return false;
        }
    }
    ncx::prealloc_verify_scratch();
    idx_scores_elems = (size_t)std::min(Tmax, idx_tile()) * (size_t)max_ctx;
    d_idx_scores = dalloc<float>(idx_scores_elems);
    idx_topk_scratch_words = std::max<size_t>((size_t)2052 + (size_t)max_ctx, (size_t)8 * (2048 + 8 + 2 * 256));
    d_idx_topk_scratch = dalloc<uint32_t>(idx_topk_scratch_words);
    logit_rows = want_golden ? std::min(Tmax, 128) : ((arch.vram_bytes >= (20ull << 30) && Tmax >= 16) ? 16 : 8);
    d_logits = dalloc<float>((size_t)logit_rows * VOCAB);
    d_xh = dalloc<float>((size_t)8 * 12288);
    wscratch_elems = std::max<size_t>(wscratch_elems, 1);
#if !defined(STRATA_USE_HIP)
    use_pp_dp4a = Tmax >= 32 && arch.sm >= 61 && pp_dp4a_requested(acfg.pp_dp4a);
    pp_dp4a_x16 = pp_x16_requested(arch.cls);
    if (use_pp_dp4a) wscratch_elems = std::max(wscratch_elems, pp_scratch_elems(Tmax, pp_dp4a_x16));
    bf16_f32_stream = (arch.sm < 70 && acfg.bf16_f32) ? st : nullptr;
    if (f16tc) {
        // no VRAM of its own (a pool slot is worth more on a 11-16 GB card; decode must not change): the expert activation buffers are idle while a trunk GEMM
        // runs (all on stream `st` for prefill rows; the second stream only exists for T <= 8), so the FP16 activation rows and the FP32 output tile live in them
        d_a16 = reinterpret_cast<__half*>(xs.a);  // [Tmax * TOPK * IDIM] floats >= [Tmax, 12288] halves
        c32_elems = (size_t)Tmax * TOPK * IDIM;
        d_c32 = xs.h;
    }
    {
        const char* ppe = std::getenv("NCX_PP_TRUNK");
        const char* ppx = std::getenv("NCX_PP_X16");
        const char* iqppe = std::getenv("NCX_IQ_PP_INT8");
        if (pack.is_gguf) {
            iq_pp_int8 = iqppe ? (std::atoi(iqppe) != 0) : (arch.sm >= 80);
            if (iq_pp_int8 && !use_pp_dp4a && Tmax >= 16 && !(ppe && std::atoi(ppe) == 0))
                use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : acfg.pp_x16);
        } else if (!use_pp_dp4a && Tmax >= 16 && !(ppe && std::atoi(ppe) == 0)) {
            use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : acfg.pp_x16);
        }
    }
    // On sm_75+ with use_pp && pp_tile active, every S8_K prefill GEMM (M >= 9) runs directly from int8 weights without dequant scratch (saves ~109 MiB VRAM).
    if (Tmax > 8 && (use_pp_dp4a || bf16_f32_stream != nullptr || !use_pp || !pp_tile || f16tc || pack.is_gguf)) d_wscratch = dalloc<bf16>(wscratch_elems);
#else
    {
        const char* iqppe = std::getenv("NCX_IQ_PP_INT8");
        if (pack.is_gguf) {
            // Live RX 7900 XT (gfx1100) A/B: native rocBLAS/WMMA BF16 prefill beats Q8_0 WMMA by +0.8% and avoids 108 MiB d_wscratch;
            // keep P18 INT8 prompt GEMM default ON on CUDA (sm >= 80, +3.2% measured on Blackwell) and opt-in via NCX_IQ_PP_INT8=1 on HIP.
            iq_pp_int8 = iqppe ? (std::atoi(iqppe) != 0) : false;
        }
    }
    // On HIP with native WMMA/fdot2 trunk GEMM active, prefill GEMMs never use d_wscratch (saves ~108 MiB VRAM; lazy fallback in qlin() remains).
    if (Tmax > 8 && !acfg.wmma_gemm) d_wscratch = dalloc<bf16>(wscratch_elems);
    ncx::hip_iq_init_act_buf();
#endif
    d_tab = dalloc<ncx::ExpDesc>(NEXP);
    CK(cudaMallocHost(&h_cpidx_pin, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_ids, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_tab_ring, (size_t)16 * NEXP * sizeof(ncx::ExpDesc)));
    CK(cudaMallocHost(&h_pairs_ring, (size_t)16 * 128 * sizeof(int)));
    used_scratch = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used_scratch = tb - fb;
    }
    (void)used0;
    if (d_stage) { CK(cudaFree(d_stage)); d_stage = nullptr; stage_cap = 0; }  // upload staging is not part of the steady footprint
    setup_experts();
    reset();
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
#if defined(STRATA_USE_HIP)
    {
        // HIP leaves a sticky "invalid argument" from an unchecked probe during setup; the per-block cudaGetLastError() checks would report it as a
        // kernel failure. Report it once (NCX_STALE_ERR_TRACE=1) and clear it so the checks only see real launch errors.
        const cudaError_t stale = cudaGetLastError();
        if (stale != cudaSuccess && std::getenv("NCX_STALE_ERR_TRACE") != nullptr)
            std::fprintf(stderr, "[ncx] stale runtime error after load: %s\n", cudaGetErrorString(stale));
    }
#endif
    std::fprintf(stderr,
                 "[ncx] READY: trunk %.2f GiB + experts %.2f GiB (%s) + state %.2f GiB; GPU used %.2f GiB of %.2f GiB (plan %.2f GiB, delta %.0f MiB); load %.1fs\n",
                 bytes_trunk / 1073741824.0, bytes_experts / 1073741824.0, tier.full ? "full" : "pool", bytes_state / 1073741824.0,
                 (tb - fb) / 1073741824.0, tb / 1073741824.0, plan_total_gib, ((double)(tb - fb) / 1073741824.0 - plan_total_gib) * 1024.0,
                 now_s() - t0);
    return true;
}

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
    const size_t split_slots = std::max<size_t>(T, 256);  // nc-fastmtp: a decode window of up to 8 rows runs 32 splits each
    static const bool gdp_fast_env = (!std::getenv("NCX_GDP_FAST") || std::atoi(std::getenv("NCX_GDP_FAST")) != 0) && !std::getenv("NCX_NO_WY");
    static const bool mqa_wr_env = !std::getenv("NCX_MQA_WR") || std::atoi(std::getenv("NCX_MQA_WR")) != 0;
    static const bool no_grp_env = std::getenv("NCX_NO_GROUPED") != nullptr && std::atoi(std::getenv("NCX_NO_GROUPED")) != 0;
    const bool skip_gdp_split = !pack.is_gguf && pp_aliasing && gdp_fast_env && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3;
    const bool compact_split = pp_aliasing && mqa_wr_env && (T > 8) && (kv_type == NcKvType::BF16) && (ATT_HEADS == 16);
    const size_t mqa_split_slots = compact_split ? size_t{256} : split_slots;  // keep 8x32 split scratch for prefill_super tail chunks (Tc <= 8)
    const bool bw_active = (acfg.bw_experts && !(std::getenv("NCX_BW") && std::atoi(std::getenv("NCX_BW")) == 0)) ||
                           (std::getenv("NCX_BW") && std::atoi(std::getenv("NCX_BW")) != 0);
    const bool i8_active = (acfg.grouped_i8 > 0) || (std::getenv("NCX_GROUPED_I8") && std::atoi(std::getenv("NCX_GROUPED_I8")) > 0);
#if !defined(STRATA_USE_HIP)
    static const bool iq_q8_env = !std::getenv("NCX_IQ_FP32") || std::atoi(std::getenv("NCX_IQ_FP32")) == 0;
    const bool skip_xs_ha = pp_aliasing && !f16tc && (
        (pack.iq_experts() && iq_q8_env) ||
        (!pack.iq_experts() && !no_grp_env && !acfg.grouped_dp4a && acfg.grouped_prefill && (i8_active || bw_active)));
#else
    const bool skip_xs_ha = false;
#endif
    const bool aq_two_plane = pack.iq_experts() || (acfg.expert_i8 >= 2 || acfg.grouped_i8 >= 2 || acfg.grouped_dp4a >= 2 || acfg.bw_experts || std::getenv("NCX_BW") != nullptr);
    const size_t aq_stride = aq_two_plane ? 8192u : 4096u;
    const bool alias_mix_exp = dmode != 0 && !f16tc && (pp_aliasing || !acfg.shortcut_overlap);
    size_t mix_ffn_base = 0, mix_ffn_end = 0;
    if (dmode) {
        mix_ffn_base = arena_used;
        // MoE shared_inter and dense_inter are mutually exclusive per layer.
        const size_t base_ffn = arena_used;
        d_shared_inter = dalloc<bf16>(T * IDIM);
        const size_t shared_end = arena_used;
        arena_used = base_ffn;
        d_dense_inter = dalloc<bf16>(T * 12288);
        arena_used = std::max(shared_end, arena_used);
        // GDP and DSA mixers are mutually exclusive per layer.
        const size_t base_mix = arena_used;
        d_gdp_fused = dalloc<bf16>(T * GDP_FUSED);
        d_gdp_q = skip_gdp_split ? nullptr : dalloc<bf16>(T * DQ);
        d_gdp_k = skip_gdp_split ? nullptr : dalloc<bf16>(T * DK);
        d_gdp_v = skip_gdp_split ? nullptr : dalloc<bf16>(T * DV);
        const size_t gdp_conv_rows = skip_gdp_split ? size_t{1} : T;  // keep 1-row fallback if prefill_super tail has Tc == 1 without gdp_fuse
        d_gdp_qc = dalloc<bf16>(gdp_conv_rows * DQ);
        d_gdp_kc = dalloc<bf16>(gdp_conv_rows * DK);
        d_gdp_vc = dalloc<bf16>(gdp_conv_rows * DV);
        d_gdp_gate = skip_gdp_split ? nullptr : dalloc<bf16>(T * DG);
        d_gdp_decay = skip_gdp_split ? nullptr : dalloc<bf16>(T * DD);
        d_gdp_beta = skip_gdp_split ? nullptr : dalloc<bf16>(T * DB);
        d_gdp_o = dalloc<bf16>(T * DG);
        d_gdp_onorm = dalloc<bf16>(T * DG);
        const size_t gdp_end = arena_used;
        arena_used = base_mix;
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
        d_split_o = dalloc<float>(mqa_split_slots * ATT_HEADS * ATT_HD);
        d_split_ml = dalloc<float>(mqa_split_slots * ATT_HEADS * 2);
        if (dmode != 1) split_slots_cap = mqa_split_slots;
        arena_used = std::max(gdp_end, arena_used);
        mix_ffn_end = arena_used;
    } else {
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
        d_split_o = dalloc<float>(split_slots * ATT_HEADS * ATT_HD);
        d_split_ml = dalloc<float>(split_slots * ATT_HEADS * 2);
        split_slots_cap = split_slots;
    }
    d_router = dalloc<float>(T * NEXP);
    d_topk_ids = dalloc<int32_t>(T * TOPK);
    d_topk_wts = dalloc<float>(T * TOPK);
    d_latent = dalloc<bf16>(T * LAT);
    d_zroute = dalloc<bf16>(T * LAT);
    d_znorm = dalloc<bf16>(T * LAT);
    xs.zp = dalloc<float>(T * LAT);
    xs.zh = dalloc<float>(T * LAT);
    if (alias_mix_exp) {
        // When shortcut_overlap is off (or in pp_begin where T > 8), mixer + shared/dense intermediates and routed-expert
        // intermediates never execute concurrently on `st`. Note xs.y stays outside the alias on steady decode scratch so
        // pp.early can hold resident outputs across the mixer; inside pp_begin (pp.early == false) xs.y aliases too.
        if (!pp_aliasing) xs.y = dalloc<float>(T * TOPK * LAT);
        const size_t after_perm = arena_used;
        arena_used = mix_ffn_base;
        xs.h = skip_xs_ha ? nullptr : dalloc<float>(T * TOPK * IDIM);
        xs.a = xs.h;
        xs.aq = dalloc<int8_t>((size_t)T * TOPK * aq_stride);
        xs.as = dalloc<float>((size_t)T * TOPK * 32);
        if (pp_aliasing) xs.y = dalloc<float>(T * TOPK * LAT);
        const size_t exp_end = arena_used;
        if (exp_end > mix_ffn_end) {
            // Re-place the small permanent buffers above max(mix_ffn_end, exp_end) so they never overlap xs.*.
            arena_used = std::max(mix_ffn_end, exp_end);
            d_router = dalloc<float>(T * NEXP);
            d_topk_ids = dalloc<int32_t>(T * TOPK);
            d_topk_wts = dalloc<float>(T * TOPK);
            d_latent = dalloc<bf16>(T * LAT);
            d_zroute = dalloc<bf16>(T * LAT);
            d_znorm = dalloc<bf16>(T * LAT);
            xs.zp = dalloc<float>(T * LAT);
            xs.zh = dalloc<float>(T * LAT);
            if (!pp_aliasing) xs.y = dalloc<float>(T * TOPK * LAT);
        } else {
            arena_used = after_perm;
        }
    } else {
        xs.h = skip_xs_ha ? nullptr : dalloc<float>(T * TOPK * IDIM);
        xs.a = skip_xs_ha ? nullptr : (f16tc ? dalloc<float>(T * TOPK * IDIM) : xs.h);
        xs.y = dalloc<float>(T * TOPK * LAT);
        xs.aq = dalloc<int8_t>((size_t)T * TOPK * aq_stride);
        xs.as = dalloc<float>((size_t)T * TOPK * 32);
    }
    d_final_h = dalloc<bf16>(T * H);
    d_pairs = dalloc<int>(T * TOPK);
}

// ---------------------------------------------------------------------------------------------
// Routed-expert storage: FULL (exact copy of Section 4 in VRAM) when the budget allows, else a POOL of uniform slots.
// ---------------------------------------------------------------------------------------------
void Engine::setup_experts() {
    CK(ncx::reserve_expert_verify() ? cudaSuccess : cudaErrorMemoryAllocation);
    if (peer_dev >= 0) {
        setup_experts_peer();
        if (!peer_pool) return;
    }
    const double t0 = now_s();
    const size_t total_experts = pack.experts.size();
    // Layer split: this stage holds only its own blocks' experts. They are one contiguous range of Section 4 (the directory is ordered by MoE layer).
    std::vector<char> own(total_experts, split_on() ? 0 : 1);
    uint64_t own_off = 0, n4 = pack.sec_len[4];
    if (split_on()) {
        uint64_t lo = n4, hi = 0;
        for (const auto& l : L) {
            if (l.ffn != 2) continue;
            for (size_t g = (size_t)l.moe_slot * NEXP; g < std::min(total_experts, (size_t)(l.moe_slot + 1) * NEXP); ++g) {
                const uint64_t o = pack.experts[g].off - pack.sec_off[4];
                own[g] = 1;
                lo = std::min<uint64_t>(lo, o);
                hi = std::max<uint64_t>(hi, o + pack.experts[g].bytes);
            }
        }
        own_off = std::min(lo, hi);
        n4 = hi - own_off;
    }
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    size_t history_reserve = 0;
    if (want_hist) {
        size_t ngdp = 0;
        for (const auto& l : L) if (l.mixer == 1) ++ngdp;
        history_reserve = gdp_history_bytes(ngdp);
    }
    double base_reserve_gib = acfg.reserve_gib;
    if (g_vram_reserve_mib >= 0 && vram_cap_gib > 0) {
        base_reserve_gib = std::min(base_reserve_gib, g_vram_reserve_mib / 1024.0);
    }
#if defined(_WIN32)
    // Issues #10420 & #10739: Windows WDDM reserves ~0.85-1.2 GiB for desktop compositor / non-paging process budget.
    // On Windows HIP, hip_compat / core/device.cu already deducts DXGI (total - local.Budget) from fb unless STRATA_WDDM_BUDGET=0;
    // applying wddm_floor on top of DXGI-budgeted fb double-squeezed 8 GB cards to 0 pool slots (#10739).
    if (g_vram_reserve_mib < 0 && !arch.integrated) {
        if (const char* wr = std::getenv("NCX_WDDM_RESERVE_MIB")) {
            base_reserve_gib = std::max(base_reserve_gib, std::atof(wr) / 1024.0);
        } else {
            const double tb_gib = (double)tb / 1073741824.0;
#if defined(STRATA_USE_HIP)
            const char* wb = std::getenv("STRATA_WDDM_BUDGET");
            const bool dxgi_budgeted = (!wb || wb[0] != '0');
            if (dxgi_budgeted) {
                if (tb_gib <= 9.0) base_reserve_gib = std::min(base_reserve_gib, 0.20);
            } else {
                const double wddm_floor = tb_gib >= 11.0 ? 1.15 : 0.75;
                base_reserve_gib = std::max(base_reserve_gib, wddm_floor);
            }
#else
            const double wddm_floor = tb_gib >= 11.0 ? 1.15 : 0.75;
            base_reserve_gib = std::max(base_reserve_gib, wddm_floor);
#endif
        }
    }
#endif
    const double vision_res = vision_loaded_gpu ? 0.0 : vision_gib_plan;
    const size_t post_alloc_reserve = (size_t)((vision_res + mtp_gib_plan) * 1073741824.0) + history_reserve;
    size_t reserve = (size_t)(base_reserve_gib * 1073741824.0) + post_alloc_reserve;
    // Issues #10420, #10435, #10660, #11641: when --vram-gib was explicitly supplied, budget_total already reflects the user's
    // --vram-reserve-mib; unified VMM PoolArena <-> KvArena handles KV growth dynamically without static ekv_hold subtraction.
    const size_t budget_reserve = (vram_cap_gib > 0) ? post_alloc_reserve : reserve;
    const size_t avail_budget = budget_total > used_now + budget_reserve ? budget_total - used_now - budget_reserve : 0;
    const size_t avail_free = fb > reserve ? fb - reserve : 0;
    const size_t avail = std::min(avail_budget, avail_free);
    uint32_t max_slab = 0;
    for (auto& x : pack.experts) max_slab = std::max(max_slab, x.bytes);
    tier.slot_bytes = max_slab;
    tier.full = !peer && !force_pool_for_elastic_kv && (n4 + (64ull << 20) <= avail);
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

