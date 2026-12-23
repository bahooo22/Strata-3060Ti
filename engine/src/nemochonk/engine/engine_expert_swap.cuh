// engine: engine_expert_swap.cuh - part 05 of the engine split. expert pool: LRU admission, async copy_stream swap, slab kernels, router-fence maps
        const bool disk = !skip_host_for_vram && nc_disk_experts_wanted(cfg, m.eb.total() * (size_t)E);
        size_t cur_off = 0;
        if (disk) {
            if (!nc_disk_pool_init(m.eb.total(), E, err)) return false;
            if (disk_pool->slot_bytes() != m.eb.total()) {
                err = "disk experts: layer expert size differs from the pool slot";
                return false;
            }
            m.disk_src.src = m.gguf_src ? m.gguf_src : &gguf;
            m.disk_src.up_name = m.gguf_up_exps;
            m.disk_src.down_name = m.gguf_down_exps;
            m.disk_src.raw_w1 = m.eb.raw_w1; m.disk_src.raw_w2 = m.eb.raw_w2;
            m.disk_src.w1_packed = m.eb.w1_packed; m.disk_src.w1_scale = m.eb.w1_scale;
            m.disk_src.w2_packed = m.eb.w2_packed; m.disk_src.w2_scale = m.eb.w2_scale;
            m.disk_src.expert_bytes = m.eb.total();
            m.disk_src.inter = cfg.expert_hidden_dim; m.disk_src.latent = cfg.expert_latent_dim;
            m.disk_src.is_kquant = m.is_kquant;
            m.disk_src.num_experts = E;
            m.disk_tag = (int)(std::hash<std::string>{}(m.gguf_up_exps) % 1000003u);
            for (int e = 0; e < E; ++e) {
                auto& sl = m.slices[(size_t)e];
                sl.w1_off = 0;
                sl.s1_off = m.eb.w1_packed;
                sl.w2_off = m.eb.w1_packed + m.eb.w1_scale;
                sl.s2_off = m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            }
            m.host_arena_bytes = 0;
            m.host_arena.reset();
            m.disk_pool = disk_pool.get();
        } else {
            for (int e = 0; e < E; ++e) {
                auto& sl = m.slices[(size_t)e];
                if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                    sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                    continue;
                }
                sl.w1_off = cur_off;
                sl.s1_off = cur_off + m.eb.w1_packed;
                sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
                sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
                cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
            }
            m.host_arena_bytes = cur_off;
            if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);
        }

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr, bool kv_only = false) {
        auto live=capturing_step ? g.live_pos : nullptr;
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, g.prepared(d.w_fused_in,GpuCtx::Slot::Attn,T), g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type, live);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, live);
        if(kv_only)return;

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version), false, live, capacity, stable);
            }
            sparse_ptr = g.d_idx_topk;
        }

        uint8_t* wo_q8 = nullptr;
        const bool our_fast = (rank >= 0 || split_fast);
        const bool stable_split = !our_fast && stable && T <= 4 && pos_start + 1 < 128 && pos_start + T >= 128;
        if (our_fast) {
            sm86::nc_mqa_fast_sm86<__nv_bfloat16>(p_q,
                static_cast<const __nv_bfloat16*>(c.k_cache), static_cast<const __nv_bfloat16*>(c.v_cache), sparse_ptr, cfg.dsa_topk,
                g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml, pos_start, T, cfg.n_heads,
                cfg.head_dim, g.stream, live, rank >= 0 ? 32 : 8, nullptr, false);
        } else if (stable_split) {
            for (int i = 0; i < T; i++)
                nc_mqa_attention(p_q + i * q_dim, c.k_cache, c.v_cache, nullptr, cfg.dsa_topk,
                    g.d_dsa_o + i * q_dim, g.d_attn_split_o, g.d_attn_split_ml,
                    pos_start + i, 1, cfg.n_heads, cfg.head_dim, g.stream, nullptr, c.kv_type, false, live);
        } else {
            const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
            const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
            wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
            nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                             g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                             pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                             nc_tc_ok(g.sm_version), live);
        }
        if (partial) nc_linear_f32(g.cublas, g.d_dsa_o, d.wo, partial, T, g.d_fp8_deq, g.stream);
        else nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, g.prepared(w.w_fused_in,GpuCtx::Slot::Attn,T), g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        if(rank>=0 || split_fast) {
            sm86::nc_gdp_conv_sm86(
                {p_q,g.d_gdp_q_c,st.q_conv,w.q_conv1d,rec?st.q_conv_hist:nullptr},
                {p_k,g.d_gdp_k_c,st.k_conv,w.k_conv1d,rec?st.k_conv_hist:nullptr},
                {p_v,g.d_gdp_v_c,st.v_conv,w.v_conv1d,rec?st.v_conv_hist:nullptr},T,dd,g.stream);
            sm86::gdp::Args args{g.d_gdp_q_c,g.d_gdp_k_c,g.d_gdp_v_c,p_d,p_b,w.A_log,w.dt_bias,
                st.ssm,g.d_gdp_o,T,dd,cfg.gdp_decay_lower_bound,rec?st.ssm_hist:nullptr,
                p_g,w.o_norm,g.d_gdp_onorm,cfg.norm_eps,g.slot(GpuCtx::Slot::Gdp,T)};
            if(T>=64 && g.wy_blocks && !rec){
                if(sm86::nc_gdp_wy_sm86(args,g.wy_blocks,g.wy_handle,g.stream)!=CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("GDP WY GEMM failed");
            } else sm86::nc_gdp_decode_sm86(args,g.stream);
            if(split_fast) nc_linear(g.cublas,g.d_gdp_onorm,w.wo,x_out,T,g.d_fp8_deq,g.stream);
            else nc_linear_f32(g.cublas,g.d_gdp_onorm,g.prepared(w.wo,GpuCtx::Slot::Gdp,T),partial,T,g.d_fp8_deq,g.stream);
            return;
        }
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // The next router D2H sync on this GPU fences reuse of the pinned map.
    void publish(GpuCtx& g, MoeLayerWeights& m) {
        std::copy_n(m.expert_to_slot.data(),512,g.h_cache_map);
        live::check(cudaMemcpyAsync(m.device_map,g.h_cache_map,512*sizeof(int),
                                    cudaMemcpyHostToDevice,g.stream));
    }

    void staged(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T, NcStats& stats,
                bool changed){
        using namespace sm86::mx;
        int counts[512]={};
        std::vector<int> cold;
        for(int i=0;i<T*10;i++){
            int e=g.h_topk_ids[i];
            if(++counts[e]==1 && m.expert_to_slot[e]<0)cold.push_back(e);
            if(m.expert_to_slot[e]<0)--stats.vram_expert_hits;
        }
        // Queue hottest misses first. Only displace a less frequent expert.
        std::vector<int> victims;
        if(cache_warm && m.adaptive){
            victims=m.slot_to_expert;
            m.adaptive->rank(cold,victims);
        } else if(stage_warm){
            victims=m.slot_to_expert;
            std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return counts[a]>counts[b];});
            std::stable_sort(victims.begin(),victims.end(),[&](int a,int b){return counts[a]<counts[b];});
        }
        Pool pool{m.d_expert_pool,eb.total(),eb.w1_packed,
                  eb.w1_packed+eb.w1_scale,eb.w1_packed+eb.w1_scale+eb.w2_packed};
        auto launch=[&](const SlabMap& map){
            slab(g.d_latent_in,pool,g.d_topk_ids,g.d_topk_wts,g.mx_work,T,
                 cfg.expert_hidden_dim,g.stream,map,cfg.clamp_scale);
        };
        SlabMap resident;
        std::copy_n(m.expert_to_slot.data(),512,resident.slot);
        if(m.vram_slots)launch(resident);
        const int batch=g.slab_size;
        for(int i=0;i<int(cold.size());i+=batch){
            int b=i/batch%2, n=std::min(batch,int(cold.size())-i);
            cudaStreamWaitEvent(g.copy_stream,g.used[b],0);
            SlabMap map;
            std::fill_n(map.slot,512,short(-1));
            for(int j=0;j<n;j++){
                int e=cold[i+j];
                map.slot[e]=j;
                cudaMemcpyAsync(g.slab[b]+j*eb.total(),m.host_w1_p(e),eb.total(),
                                cudaMemcpyHostToDevice,g.copy_stream);
            }
            cudaEventRecord(g.ready[b],g.copy_stream);
            cudaStreamWaitEvent(g.stream,g.ready[b],0);
            pool.data=g.slab[b];
            launch(map);
            for(int j=0;j<n && i+j<(cache_warm?cache_warm:stage_warm) && i+j<int(victims.size());j++){
                int old=victims[i+j], e=cold[i+j];
                if(cache_warm ? m.adaptive->warm_score(e)<=m.adaptive->warm_score(old)+1
                              : counts[e]<=counts[old]) break;
                int slot=m.expert_to_slot[old];
                live::warm(m.gpu_slot_base(slot,eb),g.slab[b]+j*eb.total(),eb.total(),g.stream,
                           old,e,m.expert_to_slot,m.slot_to_expert);
                changed=true;
                stats.lru_promotions++;
                stats.cache_d2d++;
            }
            cudaEventRecord(g.used[b],g.stream);
        }
        if(changed)publish(g,m);
        // Every original slot has been written exactly once across all the slabs.
        reduce<<<dim3(6,T),128,0,g.stream>>>(g.mx_work.partial,g.d_latent_accum);
    }

    struct MoeDispatchPlan {
        int target = -1;
        int n_gpu_tasks = 0;
        int n_gpu_groups = 0;
        int n_peer_tasks = 0;
        int n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr,
                          bool overlap_cpu = false, int promote_thresh = 0,
                          NcStats* stats_p = nullptr, MoeDispatchPlan* plan_p = nullptr) {
        NcStats dummy_stats;
        MoeDispatchPlan dummy_plan;
        NcStats& stats = stats_p ? *stats_p : dummy_stats;
        MoeDispatchPlan& plan = plan_p ? *plan_p : dummy_plan;
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        if(split_fast){
            // Cold and hot rows reduce independently, both in fixed order.
            // An all-resident layer always keeps identity slot order.
            stats.total_expert_lookups+=T*K;
            stats.vram_expert_hits+=T*K;
            const bool use_extra=arena.decoding && m.borrowed;
            const auto& slots=use_extra ? m.decode_slots : m.expert_to_slot;
            const bool packed=g.route_device && T<=4;
            if(m.device_map){
                if(packed){
                    // An admission can evict a current hit at the fence.
                    // Never elide that row's latent while a swap is pending.
                    const int* active_map=use_extra?m.decode_map:m.device_map;
                    bool skip_hot=early_cpu && (!m.adaptive || m.adaptive->pending<0);
                    sm86::ahead::publish<<<T,256,0,g.stream>>>(g.route_device,g.d_topk_ids,
                        g.d_topk_wts,g.d_latent_in,skip_hot?active_map:nullptr,
                        plan.target>=0?g.d_task_tok:nullptr,g.d_task_wt);
                }else{
                    cudaMemcpyAsync(g.h_topk_ids,g.d_topk_ids,T*K*sizeof(int),cudaMemcpyDeviceToHost,g.stream);
                    cudaMemcpyAsync(g.h_topk_wts,g.d_topk_wts,T*K*sizeof(float),cudaMemcpyDeviceToHost,g.stream);
                }
                live::check(cudaStreamSynchronize(g.stream));
                if(packed){
                    std::copy_n(g.route_host->id,T*K,g.h_topk_ids);
                    std::copy_n(g.route_host->weight,T*K,g.h_topk_wts);
                }
                auto* policy=m.adaptive.get();
                bool changed=false;
                if(policy){
                    if(policy->poll(m.promo_ev,m.expert_to_slot,m.slot_to_expert)){
                        changed=true;
                        ++stats.lru_promotions;
                        ++stats.cache_commits;
                    }
                    if(prefill ? cache_warm : cache_budget)
                        policy->observe(g.h_topk_ids,T*K,T,prefill);
                }
                if(trace.is_open()){
                    trace<<m.ckpt_prefix<<" "<<T;
                    for(int i=0;i<T*K;i++)trace<<" "<<g.h_topk_ids[i];
                    trace<<'\n';
                }
                if(stage_min && T>=stage_min){
                    // Slab kernels take their map by value. Coalesce any
                    // just-completed async admission and staged swaps into
                    // one pinned upload, never two writes per router fence.
                    staged(g,m,cfg,T,stats,changed);
                    return;
                }
                if(changed)publish(g,m);
                // Only touch the buckets actually needed by a small window.
                int active[512], count=0;
                for(int i=0;i<T*K;i++){
                    int e=g.h_topk_ids[i];
                    if(slots[e]<0){
                        if(cpu_buckets[e].empty())active[count++]=e;
                        cpu_buckets[e].push_back({i/K,g.h_topk_wts[i]});
                        --stats.vram_expert_hits;
                        ++stats.cpu_expert_misses;
                    }
                }
                bool admit=policy && !prefill && cache_budget && admissions.eligible();
                if(count){
                    if(!packed){
                        nc_bf16_to_f32(g.d_latent_in,g.d_latent_in_f32,T*L,g.stream);
                        cudaMemcpyAsync(g.h_latent_in,g.d_latent_in_f32,T*L*sizeof(float),cudaMemcpyDeviceToHost,g.stream);
                    }
                    std::sort(active,active+count);
                    plan.cpu_groups.reserve(count);
                    for(int h=0;h<count;h++){
                        int e=active[h];
                        auto& b=cpu_buckets[e];
                        for(size_t i=0;i<b.size();i+=8){
                            CpuExpertGroup cg;
                            cg.w1_packed=m.host_w1_p(e); cg.w1_scale=m.host_w1_s(e);
                            cg.w2_packed=m.host_w2_p(e); cg.w2_scale=m.host_w2_s(e);
                            cg.count=std::min<size_t>(8,b.size()-i);
                            for(int j=0;j<cg.count;j++){
                                cg.token_idx[j]=b[i+j].first;
                                cg.weight[j]=b[i+j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                        b.clear();
                    }
                    stats.cpu_groups+=plan.cpu_groups.size();
                    if(!packed)live::check(cudaStreamSynchronize(g.stream));
                    std::memset(g.h_latent_cpu,0,T*L*sizeof(float));
                    if(overlap_cpu){
                        cpu_pool->start_groups_async(plan.cpu_groups.data(),plan.cpu_groups.size(),
                            packed?g.route_host->latent:g.h_latent_in,g.h_latent_cpu,T,L,
                            cfg.expert_hidden_dim,cfg.clamp_scale);
                        plan.cpu_async_started=true;
                    }else if(packed){
                        std::copy_n(g.route_host->latent,T*L,g.h_latent_in);
                    }
