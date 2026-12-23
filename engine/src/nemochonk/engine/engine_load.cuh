// engine: engine_load.cuh - part 07 of the engine split. NcEngine::unload and load_local: host-link probe, weights/state load
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const size_t max_cg = m.is_kquant ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if(profile_split && T<=4){
            float ms=0;
            cudaEventSynchronize(g.hot_end);
            cudaEventElapsedTime(&ms,g.hot_start,g.hot_end);
            stats.hot_ms+=ms;
        }
        if (!plan.cpu_groups.empty()) {
            auto start=profile_split ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            if(profile_split){
                double dt=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                stats.wait_ms+=dt;
                if(&m==&mtp.moe)stats.draft_wait_ms+=dt;
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    const int* pipe_ids=nullptr;
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        uint64_t before=stats.cpu_expert_misses;
        if(gl.table && pipe_ids) {
            cudaMemcpyAsync(gl.token_ids,pipe_ids,T*sizeof(int),cudaMemcpyHostToDevice,gl.stream);
            gather_emb<<<dim3((H+255)/256,T),256,0,gl.stream>>>(gl.table,gl.token_ids,gl.d_emb_in,H);
        } else if(gl.table) {
            std::vector<int> ids(T);
            for(int t=0;t<T;t++)ids[t]=tok_ids[t]>=0 && tok_ids[t]<cfg.vocab_size ? tok_ids[t]:0;
            cudaMemcpyAsync(gl.token_ids,ids.data(),T*sizeof(int),cudaMemcpyHostToDevice,gl.stream);
            gather_emb<<<dim3((H+255)/256,T),256,0,gl.stream>>>(gl.table,gl.token_ids,gl.d_emb_in,H);
        } else {
            stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
            cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);
        }

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T, nullptr, has_sc && overlap_cpu, promote_thresh, &stats, &plan);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T, nullptr, split_fast && overlap_cpu, promote_thresh, &stats, &plan);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);
        stats.draft_misses+=stats.cpu_expert_misses-before;
        stats.draft_lookups+=T*cfg.num_experts_per_tok;
        ++stats.draft_calls;

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }
};

// One immutable snapshot for all devices, including concurrent TP rank loads.
// Resolve the inclusive range once; absent/disabled blocks allocate nothing.
struct NcEngine::Cvec {
    std::vector<std::vector<float>> rows;

    bool read(const NcEngineOpts& opts, const NcConfig& cfg, std::string& err) {
        if (opts.cvec_file.empty()) return true;
        if (!std::isfinite(opts.cvec_scale) || opts.cvec_first < 0 || opts.cvec_last < opts.cvec_first) {
            err = "invalid cvec scale or block range"; return false;
        }
        std::ifstream f(opts.cvec_file, std::ios::binary);
        if (!f) { err = "cannot open cvec file: " + opts.cvec_file; return false; }
        char magic[4];
        int32_t nb, dim, mr;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&nb), 4);
        f.read(reinterpret_cast<char*>(&dim), 4);
        f.read(reinterpret_cast<char*>(&mr), 4);
        if (!f || std::memcmp(magic, "NCV1", 4)) { err = "bad cvec header"; return false; }
        if (dim != cfg.dim || dim <= 0) { err = "cvec dim mismatch"; return false; }
        if (nb < 1 || nb > cfg.num_blocks() || mr < 1 || mr > NC_CVEC_MAX_RANK) {
            err = "bad cvec block count or maximum rank"; return false;
        }
        rows.resize(nb);
        int active = 0;
        for (int b = 0; b < nb; ++b) {
            int32_t rank;
            f.read(reinterpret_cast<char*>(&rank), 4);
            if (!f || rank < 0 || rank > mr) { err = "bad cvec block rank"; return false; }
            if (!rank) continue;
            auto& row = rows[b];
            row.resize(rank * (size_t(dim) + 1));
            f.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
            if (!f) { err = "truncated cvec file"; return false; }
            for (int k = 0; k < rank; ++k) row[k] *= opts.cvec_scale;
            for (float x : row) if (!std::isfinite(x)) { err = "non-finite cvec value"; return false; }
            if (b < opts.cvec_first || b > opts.cvec_last || opts.cvec_scale == 0) row.clear();
            else ++active;
        }
        if (!opts.quiet)
            std::fprintf(stderr, "[nc] cvec: %d/%d active blocks, max rank %d, scale %.3f, layers %d..%d\n",
                         active, nb, mr, opts.cvec_scale, opts.cvec_first, std::min(nb - 1, opts.cvec_last));
        return true;
    }
};

#include "tp/tp.hpp"

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    tp_.reset();
    if (!impl_) return;
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->host_pos) {
        cudaSetDevice(impl_->gpus.front().dev_id);
        for(int i=0;i<6;++i) if(impl_->steps[i]) {
            std::fprintf(stderr,"[wave] graph slot %d launches %llu\n",i,
                (unsigned long long)impl_->replays[i]);
            cudaGraphExecDestroy(impl_->steps[i]);
            impl_->steps[i]=nullptr; impl_->replays[i]=0;
        }
        cudaFreeHost(impl_->host_pos); impl_->host_pos=nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    for(auto& b:impl_->blocks)if(b.moe.registered)cudaHostUnregister(b.moe.host_arena.get());
    if(impl_->mtp.moe.registered)cudaHostUnregister(impl_->mtp.moe.host_arena.get());
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::load_local(const NcEngineOpts& opts,int rank,std::string& err,const Cvec* shared_cvec) {
    unload();
    opts_ = opts;
    impl_->expert_disk_opt = opts.expert_disk;
    impl_->load_mtp_opt = opts.load_mtp;
    impl_->disk_pool.reset();
    opts_.resolve_freeze();
    const auto& q=opts.dense_quant;
    impl_->low_bits=(q=="q6gdp"||q=="q6trunk"||q=="q6all")?6:0;
    impl_->low_trunk=q=="q6trunk"||q=="q6all";
    impl_->low_head=q=="q6all";
    impl_->low_count=0;
    impl_->low_bytes_saved=0;
    impl_->stage_min=opts.stage_min;
    impl_->stage_warm=opts_.stage_warm;
    impl_->cache_warm=opts_.cache_warm;
    impl_->cache_budget=opts_.cache_budget;
    impl_->admissions={};
    impl_->prefill=false;
    impl_->split_fast = rank<0 && opts.split_fast;
    if((opts.mtp_floor!=0 || opts.reclaim_prefill || opts.route_packet || opts.split_profile ||
        opts.split_segments || opts.draft_slots!=-1 || opts.last_slots!=-1) && !impl_->split_fast){
        err="split tuning requires --split-fast on split placement";return false;
    }
    if(!(opts.mtp_floor>=0 && opts.mtp_floor<=1) || opts.draft_slots < -1 || opts.draft_slots>512 ||
       opts.last_slots < -1 || opts.last_slots>512 ||
       ((opts.draft_slots>=0 || opts.mtp_floor>0) && !opts.load_mtp)){
        err="invalid MTP floor or split slot count (draft controls require MTP)";return false;
    }
    if(opts.reclaim_prefill && (!opts.tp_wy || opts.max_chunk<64 || opts_.stage_warm ||
        opts_.cache_budget || opts_.cache_warm ||
        (opts.stage_min && opts.stage_min<=4) || opts.vram_experts_cap_gib>=0)){
        err="reclaim needs WY, chunk >=64, static placement, no expert cap, staging off or >4";return false;
    }
    if((opts.split_segments || opts.split_profile || opts.reclaim_prefill) && opts.graphs){
        err="split profiling, segments and reclamation require full graphs off";return false;
    }
    impl_->early_cpu=opts.split_early_cpu;
    impl_->profile_split=opts.split_profile;
    impl_->reclaim=opts.reclaim_prefill;
    impl_->arena={};
    if (opts.stage_batch<1 || opts.stage_batch>48){
        err="stage batch must be in 1..48";return false;
    }
    if (opts.cache_warm<0 || opts.cache_warm>512 || opts.cache_budget<0 || opts.cache_budget>28 ||
        (opts_.cache_warm && !opts.stage_min) ||
        ((opts_.cache_warm || opts_.cache_budget) &&
         (!impl_->split_fast || opts.placement!="split" || opts.peer_device>=0 || opts_.stage_warm))) {
        err="live cache requires --placement split --split-fast, no peer or --stage-warm, "
            "--cache-budget 0..28 and --cache-warm 0..512 with --stage-min";
        return false;
    }
    if ((opts.split_early_cpu && (!impl_->split_fast || !opts.shortcut_overlap)) ||
        (opts.hint_sink && (!opts.split_early_cpu || opts.hint_ahead < 1 || opts.hint_ahead > 2))) {
        err="early CPU dispatch requires split-fast and shortcut overlap; hints require early CPU and horizon 1 or 2";
        return false;
    }
    if(impl_->low_bits && rank<0 && !impl_->split_fast){err="Q6 split requires --split-fast";return false;}
    impl_->profile.clear();
    if(impl_->trace.is_open()) impl_->trace.close();
    if(!opts.route_trace.empty()){
        impl_->trace.open(opts.route_trace);
        if(!impl_->trace){err="cannot open route trace";return false;}
    }
    if(!opts.expert_profile.empty() && opts.expert_profile != "auto" && opts.expert_profile != "off"){
        std::ifstream f(opts.expert_profile);
        std::string key;
        while(f>>key){
            auto& counts=impl_->profile[key];
            if(!counts.empty()){err="duplicate expert profile layer";return false;}
            counts.resize(512);
            for(auto& x:counts)if(!(f>>x)){err="invalid expert profile";return false;}
        }
        if(!f.eof() || impl_->profile.empty()){err="missing expert profile";return false;}
    }
    if (!impl_->low_bits && q!="bf16" && q!="fp8" && q!="q8" && q!="head" && q!="fp8+q8" &&
        q!="fp8+head" && q!="q8+head" && q!="all" && q!="q8all") {
        err="unknown dense quant mode"; return false;
    }
    impl_->quant_a=q=="all" || q.find("fp8")!=std::string::npos;
    impl_->quant_b=impl_->low_bits || q=="all" || q.find("q8")!=std::string::npos;
    impl_->q8all=impl_->low_bits || q=="q8all";
    impl_->quant_c=impl_->q8all || q=="all" || q.find("head")!=std::string::npos;
    impl_->stable=opts.stable || opts.graphs || impl_->split_fast;
    impl_->capturing_step=false; impl_->verify_ready=false;
    impl_->q8_count=0; impl_->capacity=opts.max_ctx;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    if ((impl_->stable || q!="bf16") && (impl_->is_gguf || cfg_.dim!=3072 || cfg_.num_blocks()!=40 ||
        cfg_.num_experts!=512 || opts.peer_device>=0 || opts.max_chunk<4 || opts.max_chunk>4096)) {
        err="Wave 1 requires official Nano, no asymmetric peer and chunk 4..4096"; return false;
    }
    if(impl_->split_fast && (cfg_.expert_hidden_dim!=4096 || cfg_.expert_latent_dim!=768 ||
        cfg_.num_experts_per_tok!=10 || cfg_.n_heads!=16 || cfg_.head_dim!=256 ||
        cfg_.gdp_n_qk_heads!=24 || cfg_.gdp_n_v_heads!=24 || cfg_.gdp_num_householder!=3 ||
        cfg_.gdp_qk_head_dim!=128 || cfg_.gdp_v_head_dim!=64 || cfg_.n_kv_heads!=1 ||
        cfg_.vocab_size!=262144 || cfg_.hidden_dim!=12288 || cfg_.dsa_topk!=2048)){
        err="split-fast requires official Nano shapes";return false;
    }
