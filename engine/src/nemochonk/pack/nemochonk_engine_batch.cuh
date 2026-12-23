// pack: nemochonk_engine_batch.cuh - part 02 of the nemochonk_engine split. NemoChonkBatchEngine init, workspace, graphs, bucket descriptors, resets
// -----------------------------------------------------------------------------
void NemoChonkBatchEngine::FixedBatchWorkspace::ensure(uint32_t rows, const ModelConfig& cfg) {
    max_rows = rows;
    const size_t mr = rows;
    row_token_ids.assign(mr, 0);
    row_slots.assign(mr, -1);
    active_mask.assign(mr, 0u);
    want_logits_mask.assign(mr, 0u);
    streams_cur.assign(mr * 3u * cfg.dim, 0.0f);
    streams_pre.assign(mr * 3u * cfg.dim, 0.0f);
    streams_mid.assign(mr * 3u * cfg.dim, 0.0f);
    x_mix.assign(mr * cfg.dim, 0.0f);
    u_mix.assign(mr * cfg.dim, 0.0f);
    x_ffn.assign(mr * cfg.dim, 0.0f);
    x_sc.assign(mr * cfg.dim, 0.0f);
    x_shared.assign(mr * cfg.dim, 0.0f);
    u_ffn.assign(mr * cfg.dim, 0.0f);
    h_final.assign(mr * cfg.dim, 0.0f);
    logits_out.assign(mr * cfg.vocab_size, 0.0f);

    slot_stream_ptrs.assign(mr, nullptr);
    gdp_ptrs.assign(cfg.n_gdp_layers, std::vector<GdpLayerState*>(mr, nullptr));
    dsa_ptrs.assign(cfg.n_dsa_layers, std::vector<DsaKvCache*>(mr, nullptr));
    gdp_lazy_tokens.resize(cfg.n_gdp_layers);

    gdp_ws.ensure(rows, cfg);
    dsa_ws.ensure(rows, cfg);
    moe_ws.ensure(rows, cfg);
}

bool NemoChonkBatchEngine::init(
    const NemoChonkModelWeights&  weights,
    const NemoChonkEngineOptions& opts,
    std::string*                  err
) {
    if (!weights.validate(err)) return false;
    if (opts.max_running == 0u || opts.max_running > kMaxRunningSlots) {
        if (err) *err = "max_running must be in [1..8]";
        return false;
    }

    weights_ = &weights;
    opts_    = opts;
    initialized_ = false;
    warmup_passes_ = 0u;
    eager_chunks_  = 0u;
    join_epoch_    = 0u;

    const ModelConfig& cfg = weights_->config;
    const uint64_t slot_vmm_reserve_bytes = std::max<uint64_t>(
        2ull * kVmmGranuleBytes,
        static_cast<uint64_t>(cfg.n_dsa_layers) *
        static_cast<uint64_t>(dsa_layer_bytes_per_token(opts_.kv_format, cfg.dsa_head_dim, cfg.dsa_idx_dim)) *
        std::max<uint64_t>(opts_.max_context, 4096ull)
    );

    slots_.resize(opts_.max_running);
    for (uint32_t s = 0u; s < opts_.max_running; ++s) {
        auto& sl = slots_[s];
        sl.slot_id = s;
        sl.active  = false;
        sl.finished = false;
        sl.ready_for_decode = false;
        sl.seq_pos = 0u;
        sl.streams_cur.assign(static_cast<size_t>(3u) * cfg.dim, 0.0f);
        sl.gdp.init(cfg);
        sl.dsa.init(cfg, opts_.kv_format, opts_.vram_kv_page_budget);
        sl.last_logits.assign(cfg.vocab_size, 0.0f);
        if (opts_.enable_vmm_arena) {
            if (!sl.vmm_arena.reserve(slot_vmm_reserve_bytes, kVmmGranuleBytes)) {
                if (err) *err = "Failed to reserve 2 MiB VMM arena for slot";
                return false;
            }
        }
    }

    warmup_slot_.slot_id = 0u;
    warmup_slot_.streams_cur.assign(static_cast<size_t>(3u) * cfg.dim, 0.0f);
    warmup_slot_.gdp.init(cfg);
    warmup_slot_.dsa.init(cfg, opts_.kv_format, opts_.vram_kv_page_budget);

    batch_ws_.ensure(kMaxBatchVerifyRows, cfg);

    initialized_ = true;
    if (opts_.enable_graphs) {
        if (!capture_and_warmup_graphs(err)) {
            initialized_ = false;
            return false;
        }
    }
    return true;
}

bool NemoChonkBatchEngine::capture_and_warmup_graphs(std::string* err) {
    if (!initialized_ || weights_ == nullptr) {
        if (err) *err = "Engine not initialized";
        return false;
    }

    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? nullptr : weights_->e8p_tables.data();
    const CodecOps* cops = &opts_.codec_ops;
    const TierDispatchHook* thook = &opts_.tier_hook;

    bucket_graphs_.clear();
    bucket_graphs_.resize(kGraphBucketWidths.size());
    warmup_passes_ = 0u;

    for (size_t b_idx = 0u; b_idx < kGraphBucketWidths.size(); ++b_idx) {
        const uint32_t B = kGraphBucketWidths[b_idx];
        auto& entry = bucket_graphs_[b_idx];
        entry.width = B;
        entry.cond_active = std::make_unique<gpu::CondHandle>(1u);

        compute_stream_.begin_capture();
        compute_stream_.begin_conditional_if(entry.cond_active.get());

        // 1. Embedding lookup + zero pad rows `[0 .. B-1]`
        compute_stream_.enqueue([this, B, &cfg, e8p]() {
            const uint32_t dim = cfg.dim;
            std::vector<float> emb_row(dim, 0.0f);
            for (uint32_t r = 0u; r < B; ++r) {
                float* dst = batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim;
                if (batch_ws_.active_mask[r] == 0u) {
                    std::fill_n(dst, static_cast<size_t>(3u) * dim, 0.0f);
                    continue;
                }
                const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
                    batch_ws_.row_token_ids[r], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
                ));
                builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);
                for (uint32_t s = 0u; s < 3u; ++s) {
                    std::copy_n(emb_row.data(), dim, dst + static_cast<size_t>(s) * dim);
                }
            }
        });

        // 2. Exact 44-block (or scaled `cfg.blocks.size()`) Megatron forward graph
        for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
            const MegatronBlockDesc& blk = cfg.blocks[blk_i];
            const NemoChonkBlockConnWeights& conn = weights_->block_conns[blk_i];

            // Snapshot PRE-mixer state for ShortcutMoE invariant
            compute_stream_.enqueue([this, B, &cfg]() {
                const uint32_t s3 = 3u * cfg.dim;
                for (uint32_t r = 0u; r < B; ++r) {
                    float* dst = batch_ws_.streams_pre.data() + static_cast<size_t>(r) * s3;
                    if (batch_ws_.active_mask[r] == 0u) {
                        std::fill_n(dst, s3, 0.0f);
                    } else {
                        std::copy_n(batch_ws_.streams_cur.data() + static_cast<size_t>(r) * s3, s3, dst);
                    }
                }
            });

            // 2a) Optional Mixer Sublayer
            if (blk.mixer != MixerKind::None) {
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_cur.data(),
                    conn.attn_conn.alpha,
                    conn.attn_norm.data(),
                    batch_ws_.x_mix.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );

                if (blk.mixer == MixerKind::GdpP3) {
                    const uint32_t g_slot = static_cast<uint32_t>(blk.mixer_slot);
                    gdp_sublayer_forward(
                        compute_stream_,
                        opts_.enable_lazy_gdp_commit ? &aux_stream_ : nullptr,
                        cfg,
                        weights_->gdp_layers[g_slot],
                        batch_ws_.gdp_ptrs[g_slot].data(),
                        batch_ws_.row_slots.data(),
                        g_slot,
                        batch_ws_.x_mix.data(),
                        batch_ws_.u_mix.data(),
                        batch_ws_.gdp_ws,
                        B,
                        /*single_slot_contiguous=*/false,
                        batch_ws_.active_mask.data(),
                        nullptr,
                        opts_.enable_lazy_gdp_commit ? &batch_ws_.gdp_lazy_tokens[g_slot] : nullptr,
                        e8p,
                        cops
                    );
                } else {
                    const uint32_t d_slot = static_cast<uint32_t>(blk.mixer_slot);
                    dsa_sublayer_forward(
                        compute_stream_,
                        cfg,
                        weights_->dsa_layers[d_slot],
                        batch_ws_.dsa_ptrs[d_slot].data(),
                        batch_ws_.row_slots.data(),
                        d_slot,
                        batch_ws_.x_mix.data(),
                        batch_ws_.u_mix.data(),
                        batch_ws_.dsa_ws,
                        B,
                        /*single_slot_contiguous=*/false,
                        batch_ws_.active_mask.data(),
                        nullptr,
                        nullptr,
                        e8p,
                        cops
                    );
                }

                wide_write(
                    compute_stream_,
                    batch_ws_.streams_cur.data(),
                    batch_ws_.u_mix.data(),
                    conn.attn_conn.w,
                    conn.attn_conn.gamma,
                    batch_ws_.streams_mid.data(),
                    B,
                    cfg.dim,
                    batch_ws_.active_mask.data()
                );
            } else {
                compute_stream_.enqueue([this, B, &cfg]() {
                    const uint32_t s3 = 3u * cfg.dim;
                    for (uint32_t r = 0u; r < B; ++r) {
                        float* dst = batch_ws_.streams_mid.data() + static_cast<size_t>(r) * s3;
                        if (batch_ws_.active_mask[r] == 0u) {
                            std::fill_n(dst, s3, 0.0f);
                        } else {
                            std::copy_n(batch_ws_.streams_cur.data() + static_cast<size_t>(r) * s3, s3, dst);
                        }
                    }
                });
            }

            // 2b) Optional FFN Sublayer
            if (blk.ffn == FfnKind::DenseRelu2) {
                const uint32_t f_slot = static_cast<uint32_t>(blk.ffn_slot);
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    conn.ffn_conn.alpha,
                    conn.ffn_norm.data(),
                    batch_ws_.x_ffn.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );
                dense_clamped_relu2_ffn(
                    compute_stream_,
                    cfg,
                    weights_->dense_layers[f_slot],
                    batch_ws_.x_ffn.data(),
                    batch_ws_.u_ffn.data(),
                    batch_ws_.moe_ws,
                    B,
                    batch_ws_.active_mask.data(),
                    e8p,
                    cops
                );
                wide_write(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    batch_ws_.u_ffn.data(),
                    conn.ffn_conn.w,
                    conn.ffn_conn.gamma,
                    batch_ws_.streams_cur.data(),
                    B,
                    cfg.dim,
                    batch_ws_.active_mask.data()
                );
            } else if (blk.ffn == FfnKind::ShortcutMoE) {
                const uint32_t m_slot = static_cast<uint32_t>(blk.ffn_slot);
                const MoeLayerParams& moe = weights_->moe_layers[m_slot];
                // Routed MoE reads PRE-mixer `streams_pre`; Shared Expert reads POST-mixer `streams_mid`!
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_pre.data(),
                    moe.sc_alpha.data(),
                    moe.sc_pre_norm.data(),
                    batch_ws_.x_sc.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );
                wide_read_rmsnorm(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    conn.ffn_conn.alpha,
                    conn.ffn_norm.data(),
                    batch_ws_.x_shared.data(),
                    B,
                    cfg.dim,
                    cfg.rms_eps,
                    batch_ws_.active_mask.data()
                );
                shortcut_moe_forward(
                    compute_stream_,
                    cfg,
                    moe,
                    m_slot,
                    batch_ws_.x_sc.data(),
                    batch_ws_.x_shared.data(),
                    batch_ws_.u_ffn.data(),
                    batch_ws_.moe_ws,
                    B,
                    &join_word_,
                    &join_epoch_,
                    batch_ws_.active_mask.data(),
                    e8p,
                    cops,
                    thook
                );
                wide_write(
                    compute_stream_,
                    batch_ws_.streams_mid.data(),
                    batch_ws_.u_ffn.data(),
                    conn.ffn_conn.w,
                    conn.ffn_conn.gamma,
                    batch_ws_.streams_cur.data(),
                    B,
                    cfg.dim,
                    batch_ws_.active_mask.data()
                );
            } else {
                compute_stream_.enqueue([this, B, &cfg]() {
                    const uint32_t s3 = 3u * cfg.dim;
                    for (uint32_t r = 0u; r < B; ++r) {
                        float* dst = batch_ws_.streams_cur.data() + static_cast<size_t>(r) * s3;
                        if (batch_ws_.active_mask[r] == 0u) {
                            std::fill_n(dst, s3, 0.0f);
                        } else {
                            std::copy_n(batch_ws_.streams_mid.data() + static_cast<size_t>(r) * s3, s3, dst);
                        }
                    }
                });
            }
        }

        // Join any pending lazy GDP state commits on `aux_stream_` cleanly
        if (opts_.enable_lazy_gdp_commit) {
            for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
                compute_stream_.wait_event(batch_ws_.gdp_lazy_tokens[g].done_event);
            }
        }

        // 3. Final readout + slot stream writeback + FP32 LM Head logits
        wide_read_rmsnorm(
            compute_stream_,
            batch_ws_.streams_cur.data(),
            weights_->final_readout.alpha,
            weights_->final_norm.data(),
            batch_ws_.h_final.data(),
            B,
            cfg.dim,
            cfg.rms_eps,
            batch_ws_.active_mask.data()
        );

        compute_stream_.enqueue([this, B, &cfg, e8p, cops]() {
            const uint32_t dim = cfg.dim;
            const uint32_t V   = cfg.vocab_size;
            for (uint32_t r = 0u; r < B; ++r) {
                float* l_dst = batch_ws_.logits_out.data() + static_cast<size_t>(r) * V;
                if (batch_ws_.active_mask[r] == 0u) {
                    std::fill_n(l_dst, V, 0.0f);
                    continue;
                }
                if (batch_ws_.slot_stream_ptrs[r] != nullptr) {
                    std::copy_n(
                        batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim,
                        3u * dim,
                        batch_ws_.slot_stream_ptrs[r]
                    );
                }
                if (batch_ws_.want_logits_mask[r] != 0u) {
                    const float* hr = batch_ws_.h_final.data() + static_cast<size_t>(r) * dim;
                    for (uint32_t v = 0u; v < V; ++v) {
                        l_dst[v] = quantized_dot_row(weights_->output_weight, v, hr, e8p, cops);
                    }
                } else {
                    std::fill_n(l_dst, V, 0.0f);
                }
            }
        });

        compute_stream_.end_conditional_if();
        const gpu::CapturedGraph cg = compute_stream_.end_capture();
        if (!cg.valid()) {
            if (err) *err = "Failed to capture bucket graph";
            return false;
        }
        entry.exec = compute_stream_.instantiate(cg);
        if (!entry.exec.valid()) {
            if (err) *err = "Failed to instantiate bucket graph";
            return false;
        }

        // 4. Execute 2 warm passes on dedicated `warmup_slot_` + zero pad rows + sanitize GDP state
        for (uint32_t wp = 0u; wp < 2u; ++wp) {
            std::vector<WindowTokenTask> warm_tasks = {WindowTokenTask{0u, 0, true}};
            populate_bucket_descriptors(B, warm_tasks, &warmup_slot_);
            entry.cond_active->set(1u);
            compute_stream_.launch(entry.exec);
            compute_stream_.synchronize();

            zero_pad_rows(compute_stream_, batch_ws_.h_final.data(), 1u, B, cfg.dim);
            zero_pad_rows(compute_stream_, batch_ws_.logits_out.data(), 1u, B, cfg.vocab_size);
            (void)sanitize_gdp_warmup_state(
                warmup_slot_.gdp,
                batch_ws_.streams_cur.data(),
                batch_ws_.streams_cur.size(),
                /*zero_state=*/true
            );
            warmup_slot_.dsa.reset();
            std::fill(warmup_slot_.streams_cur.begin(), warmup_slot_.streams_cur.end(), 0.0f);
            ++warmup_passes_;
        }

        // Reset stats after warmup so runtime telemetry counts inference launches cleanly
        entry.exec.reset_stats();
    }

    compute_stream_.reset_stats();
    aux_stream_.reset_stats();
    return true;
}

void NemoChonkBatchEngine::populate_bucket_descriptors(
    uint32_t                            bucket_width,
    const std::vector<WindowTokenTask>& tasks,
    BatchSlotState*                     target_slot_override
) {
    const ModelConfig& cfg = weights_->config;
    const uint32_t M = static_cast<uint32_t>(tasks.size());
    for (uint32_t r = 0u; r < bucket_width; ++r) {
        if (r < M) {
            const WindowTokenTask& t = tasks[r];
            BatchSlotState& sl = target_slot_override ? *target_slot_override : slots_.at(t.slot_id);
            batch_ws_.active_mask[r]      = 1u;
            batch_ws_.want_logits_mask[r] = t.want_logits ? 1u : 0u;
            batch_ws_.row_token_ids[r]    = t.token_id;
            batch_ws_.row_slots[r]        = static_cast<int32_t>(t.slot_id);
            batch_ws_.slot_stream_ptrs[r] = sl.streams_cur.data();
            for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
                batch_ws_.gdp_ptrs[g][r] = &sl.gdp.layers[g];
            }
            for (uint32_t d = 0u; d < cfg.n_dsa_layers; ++d) {
                batch_ws_.dsa_ptrs[d][r] = &sl.dsa.layers[d];
            }
        } else {
            batch_ws_.active_mask[r]      = 0u;
            batch_ws_.want_logits_mask[r] = 0u;
            batch_ws_.row_token_ids[r]    = 0;
            batch_ws_.row_slots[r]        = -1;
            batch_ws_.slot_stream_ptrs[r] = nullptr;
            for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
                batch_ws_.gdp_ptrs[g][r] = nullptr;
            }
            for (uint32_t d = 0u; d < cfg.n_dsa_layers; ++d) {
                batch_ws_.dsa_ptrs[d][r] = nullptr;
            }
        }
    }
}

bool NemoChonkBatchEngine::ensure_slot_vmm_capacity(BatchSlotState& slot, uint32_t target_tokens) {
    if (!opts_.enable_vmm_arena || slot.vmm_arena.reserved_bytes() == 0u) return true;
    const ModelConfig& cfg = weights_->config;
    const uint64_t per_tok = static_cast<uint64_t>(cfg.n_dsa_layers) *
                             dsa_layer_bytes_per_token(opts_.kv_format, cfg.dsa_head_dim, cfg.dsa_idx_dim);
    const uint64_t need_bytes = std::max<uint64_t>(kVmmGranuleBytes, static_cast<uint64_t>(target_tokens) * per_tok);
    const uint64_t capped = std::min(need_bytes, slot.vmm_arena.reserved_bytes());
    return slot.vmm_arena.ensure_mapped_bytes(capped);
}

void NemoChonkBatchEngine::reset_all_slots() noexcept {
    for (uint32_t s = 0u; s < slots_.size(); ++s) {
        reset_slot(s);
    }
}

void NemoChonkBatchEngine::reset_slot(uint32_t slot_id) noexcept {
    if (slot_id >= slots_.size()) return;
    auto& sl = slots_[slot_id];
    sl.active = false;
    sl.finished = false;
    sl.ready_for_decode = false;
    sl.request_id = 0u;
    sl.seq_pos = 0u;
    std::fill(sl.streams_cur.begin(), sl.streams_cur.end(), 0.0f);
    sl.gdp.reset();
    sl.dsa.reset();
    sl.prompt_tokens.clear();
    sl.prompt_cursor = 0u;
    sl.generated_tokens.clear();
    std::fill(sl.last_logits.begin(), sl.last_logits.end(), 0.0f);
    sl.next_decode_token = -1;
    sl.max_new_tokens = 0u;
    sl.prefill_chunks_run = 0u;
    sl.decode_steps_run = 0u;
}

bool NemoChonkBatchEngine::release_slot(uint32_t slot_id) noexcept {
    if (slot_id >= slots_.size()) return false;
    reset_slot(slot_id);
    if (opts_.enable_vmm_arena) {
        return slots_[slot_id].vmm_arena.trim_to_bytes(0u);
    }
    return true;
}

bool NemoChonkBatchEngine::submit_request(
    uint32_t                    slot_id,
    const std::vector<int32_t>& prompt,
    uint32_t                    max_new_tokens,
    int32_t                     eos_token,
    uint64_t                    request_id,
    std::string*                err
) {
    if (!initialized_) {
        if (err) *err = "Engine not initialized";
        return false;
    }
    if (slot_id >= opts_.max_running) {
        if (err) *err = "slot_id exceeds max_running";
        return false;
    }
    if (prompt.empty()) {
        if (err) *err = "Prompt cannot be empty";
        return false;
    }
    reset_slot(slot_id);
    auto& sl = slots_[slot_id];
    sl.active            = true;
    sl.finished          = false;
    sl.ready_for_decode  = false;
    sl.request_id        = request_id;
    sl.prompt_tokens     = prompt;
    sl.prompt_cursor     = 0u;
    sl.eos_token         = eos_token;
    sl.max_new_tokens    = max_new_tokens;
    return ensure_slot_vmm_capacity(sl, static_cast<uint32_t>(prompt.size() + max_new_tokens));
}

bool NemoChonkBatchEngine::has_unfinished_slots() const noexcept {
    for (const auto& sl : slots_) {
        if (sl.active && !sl.finished) return true;
    }
    return false;
}

int32_t NemoChonkBatchEngine::argmax_fp32(const float* logits, uint32_t vocab_size) noexcept {
    if (logits == nullptr || vocab_size == 0u) return 0;
    uint32_t best_idx = 0u;
    float best_val = logits[0];
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return static_cast<int32_t>(best_idx);
}

