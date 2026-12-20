// engine: engine_part10.cuh - part 10 of the engine split
bool NcEngine::save_prefix_checkpoint() {
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    (void)err;
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_pos_;
    }

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err) {
    if (T <= 0) return true;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    if(tp_)return tp_->forward(*this,token_ids,T,0,nullptr,need_full_logits?out_last_logits:nullptr,out_greedy_id,err);
    if(!impl_->phase(T,stats_,err))return false;
    impl_->prefill=T>4;
    if(impl_->prefill && impl_->cache_warm){
        for(auto& b:impl_->blocks) if(b.moe.adaptive)b.moe.adaptive->prompt.fill(0);
        if(impl_->mtp.moe.adaptive)impl_->mtp.moe.adaptive->prompt.fill(0);
    }
    if(!impl_->prefill && !impl_->record_gdp_hist && impl_->cache_budget)
        impl_->admissions.begin(impl_->cache_budget);
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    const bool pipe = opts_.split_pipe && opts_.graphs && !do_dump && T>opts_.max_chunk;
    // Keep all asynchronous token transfers immutable until the last stage drains.
    int* prompt = reinterpret_cast<int*>(impl_->h_emb_stage);
    if(pipe)for(int i=0;i<T;i++)prompt[i]=token_ids[i]>=0 && token_ids[i]<cfg_.vocab_size ? token_ids[i]:0;
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr,
                                        chunk, impl_->checkpoints);

        auto& g0=impl_->gpus.front();
        auto& gl=impl_->gpus.back();
        uint8_t* head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        bool verify=impl_->record_gdp_hist && T==4;
        // A one-row adaptive verifier records GDP history and must not
        // replay the ordinary one-row graph (which also updates draft state).
        bool graph=opts_.graphs && !do_dump && ((T==1 && !impl_->record_gdp_hist) || verify) &&
                   !(cur_pos_+1<128 && cur_pos_+T>=128) &&
                   !(cur_pos_<cfg_.dsa_topk && cur_pos_+T>cfg_.dsa_topk);
        int slot=(verify?3:0)+(cur_pos_+chunk>cfg_.dsa_topk?2:(cur_pos_+chunk>=128?1:0));
        auto& executable=impl_->steps[slot];
        if(!pipe) {
            if (token_ids) {
                if (g0.table) for(int t=0;t<chunk;t++){
                    int tid=token_ids[done+t];
                    if(tid<0||tid>=cfg_.vocab_size)tid=0;
                    reinterpret_cast<int*>(impl_->h_emb_stage)[t]=tid;
                }
                else impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
            } else {
                std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
            }
        }
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        if(graph)*impl_->host_pos=cur_pos_;
        if(!graph || !executable) {
        if(graph) {
            NC_CUDA_CHECK(cudaStreamBeginCapture(g0.stream,cudaStreamCaptureModeThreadLocal));
            impl_->capturing_step=true;
        }
        if(g0.table){
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.token_ids,prompt+(pipe?done:0),chunk*sizeof(int),cudaMemcpyHostToDevice,g0.stream));
            gather_emb<<<dim3((H+255)/256,chunk),256,0,g0.stream>>>(g0.table,g0.token_ids,g0.d_emb_in,H);
        }else{
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in,impl_->h_emb_stage,
                size_t(chunk)*H*2,cudaMemcpyHostToDevice,g0.stream));
        }
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if(graph || pipe){
                    NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                    NC_CUDA_CHECK(cudaEventRecord(gprev.handoff,gprev.stream));
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream,gprev.handoff,0));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams,gprev.d_streams,sbytes,cudaMemcpyDeviceToDevice,g.stream));
                    if(pipe){
                        // Source may reuse its activation buffer as soon as the peer read completes.
                        NC_CUDA_CHECK(cudaEventRecord(g.consumed,g.stream));
                        NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
                        NC_CUDA_CHECK(cudaStreamWaitEvent(gprev.stream,g.consumed,0));
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    }
                } else if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            if(graph) NC_CUDA_CHECK(cudaMemcpyAsync(g.live_pos,impl_->host_pos,sizeof(int),cudaMemcpyHostToDevice,g.stream));
            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                if (spec.ffn == FfnKind::MOE) {
                    if (opts_.hint_sink && bw.moe.device_map && chunk<=4) {
                        // Predict before this MoE runs. Reuse scratch only until the
                        // real shortcut projection overwrites it. No cross-device reads.
                        for (int j=b+1; j<b1; ++j) {
                            auto& future = impl_->blocks[j];
                            if (future.spec.ffn != FfnKind::MOE || !future.moe.device_map ||
                                future.spec.moe_idx != spec.moe_idx + opts_.hint_ahead) continue;
                            auto& m = future.moe;
                            moe_plan.target = future.spec.moe_idx;
                            nc_wide_read_rmsnorm(g.d_streams, m.d_shortcut_read_logit,
                                m.shortcut_pre_norm, g.d_shortcut, chunk, H, R, cfg_.norm_eps, g.stream);
                            nc_linear_f32(g.cublas, g.d_shortcut, m.gate, g.d_router_logits, chunk, g.d_fp8_deq, g.stream);
                            nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_task_tok, g.d_task_wt,
                                chunk, cfg_.num_experts, 10, 1.f, cfg_.router_bias_in_score_space, g.stream);
                            break;
                        }
                    }
                    nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                         bw.moe.shortcut_pre_norm, g.d_shortcut,
                                         chunk, H, R, cfg_.norm_eps, g.stream, cfg_.is_gguf);
                    impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, nullptr, opts_.shortcut_overlap, opts_.promote_thresh, &stats_, &moe_plan);
                    if (moe_plan.target >= 0) {
                        for (int r=0; r<chunk; ++r) {
                            NcExpertHint hint{moe_plan.target, opts_.hint_ahead, r};
                            std::copy_n(g.route_host->predicted + 10*r, 10, hint.ids);
                            std::copy_n(g.route_host->score + 10*r, 10, hint.confidence);
                            opts_.hint_sink(opts_.hint_context, hint);
                        }
                    }
                }

                // GDP has no position-dependent host arguments. Capture only this
                // GPU island, outside routing, peer handoffs and the CPU join.
                bool segment=opts_.split_segments && chunk<=4 && !do_dump && spec.mixer==MixerKind::GDP;
                int key=8*b+2*(chunk-1)+int(impl_->record_gdp_hist);
                auto* exec=segment ? &g.segments[key] : nullptr;
                if(!exec || !*exec){
                if(exec)NC_CUDA_CHECK(cudaStreamBeginCapture(g.stream,cudaStreamCaptureModeThreadLocal));
                nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                     bw.attn_norm, g.d_normed,
                                     chunk, H, R, cfg_.norm_eps, g.stream, cfg_.is_gguf);
                if (spec.mixer == MixerKind::GDP) {
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk);
                } else {
                    impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk);
                }
                nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                              bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                              cfg_.wide_max_forget, chunk, H, R, g.stream, cfg_.is_gguf);
                bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                if(exec){
                    cudaGraph_t dag=nullptr;
                    NC_CUDA_CHECK(cudaStreamEndCapture(g.stream,&dag));
                    auto rc=cudaGraphInstantiate(exec,dag,nullptr,nullptr,0);
                    cudaGraphDestroy(dag);
                    NC_CUDA_CHECK(rc);
                }
                }
                if(exec)NC_CUDA_CHECK(cudaGraphLaunch(*exec,g.stream));
                if (spec.ffn == FfnKind::DENSE) {
                    const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                    uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         chunk, H, R, cfg_.norm_eps, g.stream, cfg_.is_gguf, ffn_q8);
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                    uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                    nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, cfg_.is_gguf);
                    bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                } else if (spec.ffn == FfnKind::MOE) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         chunk, H, R, cfg_.norm_eps, g.stream, cfg_.is_gguf);
                    impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk);
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, cfg_.is_gguf);
                    bw.project_streams(g.d_streams, chunk, H, R, g.stream);
                }

                if (do_dump && done == 0 && (b < cfg_.num_blocks())) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += chunk;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                impl_->pipe_ids=pipe?prompt+done:nullptr;
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    // Without a device embedding table, trunk and draft share a
                    // pinned host buffer. A fully resident MoE has no router D2H
                    // fence. Finish reading the buffer before either side rewrites it.
                    bool shared_stage=impl_->split_fast && !gl.table && mtp_batch>1 &&
                                      !impl_->mtp.moe.device_map;
                    if(shared_stage && placement_.total_moe_experts==placement_.total_vram_experts){
                        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
                        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                    }
                    impl_->pipe_ids=pipe?prompt+done+1:nullptr;
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                    if(shared_stage && !is_last_chunk)NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                }
            }
        }

        impl_->pipe_ids=nullptr;
        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        if(graph){
            nc_linear_f32(gl.cublas,gl.d_final_h,gl.output_w,gl.d_logits,chunk,gl.d_fp8_deq,gl.stream,
                          (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            for(int i=0;i<chunk;i++)
                nc_argmax_f32(gl.d_logits+size_t(i)*cfg_.vocab_size,cfg_.vocab_size,gl.d_argmax_id+i,gl.d_argmax_val+i,gl.stream);
            if(n_gpus>1) {
                NC_CUDA_CHECK(cudaEventRecord(gl.handoff,gl.stream));
                NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                NC_CUDA_CHECK(cudaStreamWaitEvent(g0.stream,gl.handoff,0));
            }
            cudaGraph_t dag=nullptr;
            impl_->capturing_step=false;
            NC_CUDA_CHECK(cudaStreamEndCapture(g0.stream,&dag));
            auto rc=cudaGraphInstantiate(&executable,dag,nullptr,nullptr,0);
            cudaGraphDestroy(dag);
            NC_CUDA_CHECK(rc);
        }
        } else {
            uint64_t hits=uint64_t(chunk)*cfg_.num_moe_layers*cfg_.num_experts_per_tok;
            stats_.total_expert_lookups+=hits;
            stats_.vram_expert_hits+=hits;
        }
        if(graph){
            NC_CUDA_CHECK(cudaGraphLaunch(executable,g0.stream));
            ++impl_->replays[slot];
            NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        }
        impl_->verify_ready=graph && verify;
        const auto* final_row=gl.d_final_h+size_t(chunk-1)*H;
        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (!graph && (need_full_logits || out_greedy_id != nullptr)) {
                nc_linear_f32(gl.cublas, final_row, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
