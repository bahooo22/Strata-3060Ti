// engine: engine_mtp_vision.cuh - part 11 of the engine split. MTP steps (greedy/sample/split), mmproj vision encode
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
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                if(!graph) nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
    }
    return true;
}

bool NcEngine::set_mtp_floor(float floor) {
    if(!impl_->split_fast || !impl_->mtp.loaded || opts_.graphs || !(floor>=0 && floor<=1))return false;
    opts_.mtp_floor=floor;
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               int max_drafts) {
    out_tokens.clear();
    const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
    if(tp_ && placement_.mtp_loaded && depth>0 && cur_pos_<opts_.max_ctx-1)
        return tp_->forward(*this,&last_token,1,std::min({depth,draft_cap,opts_.max_chunk-1,opts_.max_ctx-cur_pos_-1}),&out_tokens,nullptr,nullptr,err);
    return step_split(last_token,std::min(depth,draft_cap),out_tokens,err,nullptr);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err, max_drafts);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    out_tokens.clear();
    const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
    const int hard_cap = std::min(draft_cap, std::max(0, opts_.max_ctx - cur_pos_ - 1)); // history holds up to 1 + 5 = 6 positions
    depth = std::min(depth, hard_cap);
    const int lookup_cap = std::min(hard_cap, nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk));
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 && lookup_cap >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(lookup_cap, 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            int pred = 0;
            cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.d_rb_desc == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                g.d_rb_desc = d_tmp;                    // published only once complete
                g.n_rb_desc = (int)descs.size();
                g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    gl.d_mtp_x, false, 0, stats_);
            }
        }
    }
    return true;
}


bool NcEngine::step_split(int last_token,int depth,std::vector<int>& out_tokens,
                          std::string& err,std::vector<float>* first_logits) {
    if (!impl_->mtp.loaded || depth <= 0 || (impl_->split_fast && cur_pos_>=opts_.max_ctx-1)) {
        int nxt = 0;
        if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) return false;
        out_tokens.push_back(nxt);
        return true;
    }
    depth = impl_->split_fast ? std::min({depth,3,opts_.max_ctx-cur_pos_-1}) : std::min(depth,3); // history holds 1 + 3 = 4 positions

    const int H = cfg_.dim;
    auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;
    if(!impl_->phase(1,stats_,err))return false;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    using Clock=std::chrono::steady_clock;
    auto start=opts_.split_profile ? Clock::now() : Clock::time_point{};

    // 1. Draft `depth` tokens sequentially using 1-layer MTP head
    impl_->prefill=false;
    if(impl_->cache_budget)impl_->admissions.begin(impl_->cache_budget);
    std::vector<int> draft_ids;
    draft_ids.reserve((size_t)depth);
    int cur_tok = last_token;
    __nv_bfloat16* cur_h = gl.d_saved_last_h;

    for (int d = 0; d < depth; ++d) {
        if (m.pos >= opts_.max_ctx) break;
        impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                            opts_.shortcut_overlap, opts_.promote_thresh, stats_);
        cur_h = gl.d_final_h;
        nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream);
        nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int pair[2]={};
        if(opts_.mtp_floor>0){
            draft_sum<<<32,256,0,gl.stream>>>(gl.d_logits,cfg_.vocab_size,gl.d_argmax_val);
            draft_probability<<<1,32,0,gl.stream>>>(gl.d_argmax_val,gl.d_argmax_id);
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(pair,gl.d_argmax_id,opts_.mtp_floor>0?sizeof(pair):sizeof(int),
                                      cudaMemcpyDeviceToHost,gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        int pred=pair[0];
        float probability;
        std::memcpy(&probability,pair+1,sizeof(float));
        if(!draft_allowed(probability,opts_.mtp_floor))break;
        draft_ids.push_back(pred);
        cur_tok = pred;
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();
    auto draft_end=opts_.split_profile ? Clock::now() : Clock::time_point{};
    auto misses=stats_.cpu_expert_misses, groups=stats_.cpu_groups;
    double hot=stats_.hot_ms;
    ++stats_.widths[Vlen-1];

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    if(!impl_->verify_ready){
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream);
    for (int i = 0; i < Vlen; ++i) {
        nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                      gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
    }
    }
    if(first_logits){
        first_logits->resize(cfg_.vocab_size);
        NC_CUDA_CHECK(cudaMemcpyAsync(first_logits->data(),gl.d_logits,
            size_t(cfg_.vocab_size)*sizeof(float),cudaMemcpyDeviceToHost,gl.stream));
    }
    std::vector<int> target_ids((size_t)Vlen);
    NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    if(opts_.split_profile){
        stats_.draft_ms+=std::chrono::duration<double,std::milli>(draft_end-start).count();
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-draft_end).count();
        stats_.verify_ms+=ms;
        if(Vlen==4){
            ++stats_.four_windows;
            stats_.four_misses+=stats_.cpu_expert_misses-misses;
            stats_.four_groups+=stats_.cpu_groups-groups;
            stats_.four_hot_ms+=stats_.hot_ms-hot;
            stats_.four_verify_ms+=ms;
        }
    }

    int accepted = 0;
    // The teacher supplies the next token. Commit one target row even on agreement.
    if(first_logits)out_tokens.push_back(target_ids.front());
    else for (int d = 0; d < (int)draft_ids.size(); ++d) {
        // Match TP4: emit EOS but leave it unconsumed. Otherwise the next
        // chat turn starts at a different batch boundary than ordinary Base.
        if (impl_->split_fast && target_ids[d]==2) {
            out_tokens.push_back(2);
            break;
        }
        if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
            out_tokens.push_back(draft_ids[(size_t)d]);
            accepted++;
        } else {
            out_tokens.push_back(target_ids[(size_t)d]);
            break;
        }
    }
    if (!first_logits && accepted == (int)draft_ids.size()) {
        out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
    }

    stats_.mtp_drafted += (uint64_t)draft_ids.size();
    stats_.mtp_accepted += (uint64_t)accepted;
    stats_.mtp_steps += 1;

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (10 microseconds D2D!)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            cudaSetDevice(g.dev_id);
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemcpyAsync(gs.q_conv, gs.q_conv_hist + (size_t)accepted * q_sz, q_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.k_conv, gs.k_conv_hist + (size_t)accepted * k_sz, k_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.v_conv, gs.v_conv_hist + (size_t)accepted * v_sz, v_sz * 2, cudaMemcpyDeviceToDevice, g.stream);
            cudaMemcpyAsync(gs.ssm,    gs.ssm_hist    + (size_t)accepted * s_sz, s_sz * 4, cudaMemcpyDeviceToDevice, g.stream);
        }
        if (opts_.graphs) {
            auto& root=impl_->gpus.front();
            for (size_t r=1;r<impl_->gpus.size();++r) {
                auto& g=impl_->gpus[r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaEventRecord(g.handoff,g.stream));
                NC_CUDA_CHECK(cudaSetDevice(root.dev_id));
                NC_CUDA_CHECK(cudaStreamWaitEvent(root.stream,g.handoff,0));
            }
        }
        cur_pos_ = saved_pos + accepted + 1;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        m.pos = saved_mtp_pos + accepted + 1;
    } else {
        // All drafts accepted + bonus token! Fill the 1 missing MTP KV slot for draft_{depth-1} so MTP cache stays 100% contiguous!
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        // At K=0 the rejected draft already appended the one committed
        // input to the draft KV. Do not roll it back or run it twice.
        m.pos = saved_mtp_pos + std::max(accepted,1);
        if (m.pos < opts_.max_ctx && accepted > 0) {
            impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                gl.d_mtp_x, impl_->split_fast && opts_.shortcut_overlap, 0, stats_);
        }
        // d_saved_last_h already points to gl.d_final_h[accepted] (last row of verify_in)!
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
