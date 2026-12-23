// pack: nemochonk_engine_forward.cuh - part 03 of the nemochonk_engine split. batch engine forward: eager window, long prefill chunk, continuous batch
bool NemoChonkBatchEngine::execute_window_eager(
    const std::vector<WindowTokenTask>& tasks,
    BatchSlotState*                     target_slot_override
) {
    const uint32_t M = static_cast<uint32_t>(tasks.size());
    if (M == 0u || M > kMaxBatchVerifyRows) return false;
    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? nullptr : weights_->e8p_tables.data();
    const CodecOps* cops = &opts_.codec_ops;
    const TierDispatchHook* thook = &opts_.tier_hook;

    populate_bucket_descriptors(M, tasks, target_slot_override);

    compute_stream_.enqueue([this, M, &cfg, e8p]() {
        const uint32_t dim = cfg.dim;
        std::vector<float> emb_row(dim, 0.0f);
        for (uint32_t r = 0u; r < M; ++r) {
            float* dst = batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim;
            const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
                batch_ws_.row_token_ids[r], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
            ));
            builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);
            for (uint32_t s = 0u; s < 3u; ++s) {
                std::copy_n(emb_row.data(), dim, dst + static_cast<size_t>(s) * dim);
            }
        }
    });

    for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
        const MegatronBlockDesc& blk = cfg.blocks[blk_i];
        const NemoChonkBlockConnWeights& conn = weights_->block_conns[blk_i];

        std::copy_n(batch_ws_.streams_cur.data(), static_cast<size_t>(M) * 3u * cfg.dim, batch_ws_.streams_pre.data());

        if (blk.mixer != MixerKind::None) {
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_cur.data(),
                conn.attn_conn.alpha, conn.attn_norm.data(),
                batch_ws_.x_mix.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            if (blk.mixer == MixerKind::GdpP3) {
                const uint32_t g_slot = static_cast<uint32_t>(blk.mixer_slot);
                gdp_sublayer_forward(
                    compute_stream_,
                    opts_.enable_lazy_gdp_commit ? &aux_stream_ : nullptr,
                    cfg, weights_->gdp_layers[g_slot],
                    batch_ws_.gdp_ptrs[g_slot].data(), batch_ws_.row_slots.data(), g_slot,
                    batch_ws_.x_mix.data(), batch_ws_.u_mix.data(), batch_ws_.gdp_ws,
                    M, /*single_slot_contiguous=*/false, batch_ws_.active_mask.data(), nullptr,
                    opts_.enable_lazy_gdp_commit ? &batch_ws_.gdp_lazy_tokens[g_slot] : nullptr, e8p, cops
                );
            } else {
                const uint32_t d_slot = static_cast<uint32_t>(blk.mixer_slot);
                dsa_sublayer_forward(
                    compute_stream_, cfg, weights_->dsa_layers[d_slot],
                    batch_ws_.dsa_ptrs[d_slot].data(), batch_ws_.row_slots.data(), d_slot,
                    batch_ws_.x_mix.data(), batch_ws_.u_mix.data(), batch_ws_.dsa_ws,
                    M, /*single_slot_contiguous=*/false, batch_ws_.active_mask.data(),
                    nullptr, nullptr, e8p, cops
                );
            }
            wide_write(
                compute_stream_, batch_ws_.streams_cur.data(), batch_ws_.u_mix.data(),
                conn.attn_conn.w, conn.attn_conn.gamma,
                batch_ws_.streams_mid.data(), M, cfg.dim, batch_ws_.active_mask.data()
            );
        } else {
            std::copy_n(batch_ws_.streams_cur.data(), static_cast<size_t>(M) * 3u * cfg.dim, batch_ws_.streams_mid.data());
        }

        if (blk.ffn == FfnKind::DenseRelu2) {
            const uint32_t f_slot = static_cast<uint32_t>(blk.ffn_slot);
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                batch_ws_.x_ffn.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            dense_clamped_relu2_ffn(
                compute_stream_, cfg, weights_->dense_layers[f_slot],
                batch_ws_.x_ffn.data(), batch_ws_.u_ffn.data(), batch_ws_.moe_ws,
                M, batch_ws_.active_mask.data(), e8p, cops
            );
            wide_write(
                compute_stream_, batch_ws_.streams_mid.data(), batch_ws_.u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                batch_ws_.streams_cur.data(), M, cfg.dim, batch_ws_.active_mask.data()
            );
        } else if (blk.ffn == FfnKind::ShortcutMoE) {
            const uint32_t m_slot = static_cast<uint32_t>(blk.ffn_slot);
            const MoeLayerParams& moe = weights_->moe_layers[m_slot];
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_pre.data(),
                moe.sc_alpha.data(), moe.sc_pre_norm.data(),
                batch_ws_.x_sc.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            wide_read_rmsnorm(
                compute_stream_, batch_ws_.streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                batch_ws_.x_shared.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
            );
            shortcut_moe_forward(
                compute_stream_, cfg, moe, m_slot,
                batch_ws_.x_sc.data(), batch_ws_.x_shared.data(), batch_ws_.u_ffn.data(),
                batch_ws_.moe_ws, M, &join_word_, &join_epoch_,
                batch_ws_.active_mask.data(), e8p, cops, thook
            );
            wide_write(
                compute_stream_, batch_ws_.streams_mid.data(), batch_ws_.u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                batch_ws_.streams_cur.data(), M, cfg.dim, batch_ws_.active_mask.data()
            );
        } else {
            std::copy_n(batch_ws_.streams_mid.data(), static_cast<size_t>(M) * 3u * cfg.dim, batch_ws_.streams_cur.data());
        }
    }

    if (opts_.enable_lazy_gdp_commit) {
        for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
            compute_stream_.wait_event(batch_ws_.gdp_lazy_tokens[g].done_event);
        }
    }

    wide_read_rmsnorm(
        compute_stream_, batch_ws_.streams_cur.data(),
        weights_->final_readout.alpha, weights_->final_norm.data(),
        batch_ws_.h_final.data(), M, cfg.dim, cfg.rms_eps, batch_ws_.active_mask.data()
    );

    compute_stream_.enqueue([this, M, &cfg, e8p, cops]() {
        const uint32_t dim = cfg.dim;
        const uint32_t V   = cfg.vocab_size;
        for (uint32_t r = 0u; r < M; ++r) {
            if (batch_ws_.slot_stream_ptrs[r] != nullptr) {
                std::copy_n(
                    batch_ws_.streams_cur.data() + static_cast<size_t>(r) * 3u * dim,
                    3u * dim,
                    batch_ws_.slot_stream_ptrs[r]
                );
            }
            float* l_dst = batch_ws_.logits_out.data() + static_cast<size_t>(r) * V;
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
    compute_stream_.synchronize();
    return true;
}

bool NemoChonkBatchEngine::execute_long_prefill_chunk(
    BatchSlotState&     slot,
    const int32_t*      tokens,
    uint32_t            chunk_len,
    bool                compute_last_logits,
    std::vector<float>* out_last_logits,
    std::vector<float>* out_last_hidden
) {
    if (chunk_len == 0u) return true;
    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? nullptr : weights_->e8p_tables.data();
    const CodecOps* cops = &opts_.codec_ops;
    const TierDispatchHook* thook = &opts_.tier_hook;

    ensure_slot_vmm_capacity(slot, slot.seq_pos + chunk_len);

    // Dedicated non-borrowing long-prefill workspace (never borrows from `batch_ws_`!)
    std::vector<float> streams_cur(static_cast<size_t>(chunk_len) * 3u * cfg.dim, 0.0f);
    std::vector<float> streams_pre(static_cast<size_t>(chunk_len) * 3u * cfg.dim, 0.0f);
    std::vector<float> streams_mid(static_cast<size_t>(chunk_len) * 3u * cfg.dim, 0.0f);
    std::vector<float> x_mix(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> u_mix(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> x_ffn(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> x_sc(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> x_shared(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> u_ffn(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);
    std::vector<float> h_final(static_cast<size_t>(chunk_len) * cfg.dim, 0.0f);

    GdpWorkspace local_gdp_ws;
    DsaWorkspace local_dsa_ws;
    MoeWorkspace local_moe_ws;
    local_gdp_ws.ensure(chunk_len, cfg);
    local_dsa_ws.ensure(chunk_len, cfg);
    local_moe_ws.ensure(chunk_len, cfg);

    std::vector<float> emb_row(cfg.dim, 0.0f);
    for (uint32_t t = 0u; t < chunk_len; ++t) {
        const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
            tokens[t], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
        ));
        builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);
        float* dst = streams_cur.data() + static_cast<size_t>(t) * 3u * cfg.dim;
        for (uint32_t s = 0u; s < 3u; ++s) {
            std::copy_n(emb_row.data(), cfg.dim, dst + static_cast<size_t>(s) * cfg.dim);
        }
    }

    for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
        const MegatronBlockDesc& blk = cfg.blocks[blk_i];
        const NemoChonkBlockConnWeights& conn = weights_->block_conns[blk_i];

        std::copy(streams_cur.begin(), streams_cur.end(), streams_pre.begin());

        if (blk.mixer != MixerKind::None) {
            wide_read_rmsnorm(
                compute_stream_, streams_cur.data(),
                conn.attn_conn.alpha, conn.attn_norm.data(),
                x_mix.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            if (blk.mixer == MixerKind::GdpP3) {
                const uint32_t g_slot = static_cast<uint32_t>(blk.mixer_slot);
                GdpLayerState* st_ptr = &slot.gdp.layers[g_slot];
                GdpLazyCommitToken ltok;
                gdp_sublayer_forward(
                    compute_stream_,
                    opts_.enable_lazy_gdp_commit ? &aux_stream_ : nullptr,
                    cfg, weights_->gdp_layers[g_slot], &st_ptr, nullptr, g_slot,
                    x_mix.data(), u_mix.data(), local_gdp_ws, chunk_len,
                    /*single_slot_contiguous=*/true, nullptr, nullptr,
                    opts_.enable_lazy_gdp_commit ? &ltok : nullptr, e8p, cops
                );
                if (opts_.enable_lazy_gdp_commit && ltok.pending) {
                    compute_stream_.wait_event(ltok.done_event);
                }
            } else {
                const uint32_t d_slot = static_cast<uint32_t>(blk.mixer_slot);
                std::vector<DsaKvCache*> cache_ptrs(chunk_len, &slot.dsa.layers[d_slot]);
                dsa_sublayer_forward(
                    compute_stream_, cfg, weights_->dsa_layers[d_slot],
                    cache_ptrs.data(), nullptr, d_slot,
                    x_mix.data(), u_mix.data(), local_dsa_ws, chunk_len,
                    /*single_slot_contiguous=*/true, nullptr, nullptr, nullptr, e8p, cops
                );
            }
            wide_write(
                compute_stream_, streams_cur.data(), u_mix.data(),
                conn.attn_conn.w, conn.attn_conn.gamma,
                streams_mid.data(), chunk_len, cfg.dim
            );
        } else {
            std::copy(streams_cur.begin(), streams_cur.end(), streams_mid.begin());
        }

        if (blk.ffn == FfnKind::DenseRelu2) {
            const uint32_t f_slot = static_cast<uint32_t>(blk.ffn_slot);
            wide_read_rmsnorm(
                compute_stream_, streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                x_ffn.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            dense_clamped_relu2_ffn(
                compute_stream_, cfg, weights_->dense_layers[f_slot],
                x_ffn.data(), u_ffn.data(), local_moe_ws, chunk_len, nullptr, e8p, cops
            );
            wide_write(
                compute_stream_, streams_mid.data(), u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                streams_cur.data(), chunk_len, cfg.dim
            );
        } else if (blk.ffn == FfnKind::ShortcutMoE) {
            const uint32_t m_slot = static_cast<uint32_t>(blk.ffn_slot);
            const MoeLayerParams& moe = weights_->moe_layers[m_slot];
            wide_read_rmsnorm(
                compute_stream_, streams_pre.data(),
                moe.sc_alpha.data(), moe.sc_pre_norm.data(),
                x_sc.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            wide_read_rmsnorm(
                compute_stream_, streams_mid.data(),
                conn.ffn_conn.alpha, conn.ffn_norm.data(),
                x_shared.data(), chunk_len, cfg.dim, cfg.rms_eps
            );
            shortcut_moe_forward(
                compute_stream_, cfg, moe, m_slot,
                x_sc.data(), x_shared.data(), u_ffn.data(),
                local_moe_ws, chunk_len, &join_word_, &join_epoch_,
                nullptr, e8p, cops, thook
            );
            wide_write(
                compute_stream_, streams_mid.data(), u_ffn.data(),
                conn.ffn_conn.w, conn.ffn_conn.gamma,
                streams_cur.data(), chunk_len, cfg.dim
            );
        } else {
            std::copy(streams_mid.begin(), streams_mid.end(), streams_cur.begin());
        }
    }

    wide_read_rmsnorm(
        compute_stream_, streams_cur.data(),
        weights_->final_readout.alpha, weights_->final_norm.data(),
        h_final.data(), chunk_len, cfg.dim, cfg.rms_eps
    );
    compute_stream_.synchronize();

    std::copy_n(
        streams_cur.data() + static_cast<size_t>(chunk_len - 1u) * 3u * cfg.dim,
        3u * cfg.dim,
        slot.streams_cur.data()
    );

    const float* h_last = h_final.data() + static_cast<size_t>(chunk_len - 1u) * cfg.dim;
    if (out_last_hidden != nullptr) {
        out_last_hidden->assign(h_last, h_last + cfg.dim);
    }

    if (compute_last_logits) {
        slot.last_logits.resize(cfg.vocab_size);
        for (uint32_t v = 0u; v < cfg.vocab_size; ++v) {
            slot.last_logits[v] = quantized_dot_row(weights_->output_weight, v, h_last, e8p, cops);
        }
        if (out_last_logits != nullptr) {
            *out_last_logits = slot.last_logits;
        }
    }

    slot.seq_pos += chunk_len;
    ++eager_chunks_;
    return true;
}

bool NemoChonkBatchEngine::forward_batch_window(
    const std::vector<WindowTokenTask>& tasks,
    std::vector<std::vector<float>>*    out_logits,
    std::vector<std::vector<float>>*    out_hidden,
    bool                                force_eager,
    std::string*                        err
) {
    if (!initialized_) {
        if (err) *err = "Engine not initialized";
        return false;
    }
    const uint32_t M = static_cast<uint32_t>(tasks.size());
    if (M == 0u) return true;
    if (M > kMaxBatchVerifyRows) {
        if (err) *err = "Batch window exceeds 64 rows";
        return false;
    }
    for (const auto& t : tasks) {
        if (t.slot_id >= opts_.max_running) {
            if (err) *err = "Task slot_id out of range";
            return false;
        }
        auto& sl = slots_[t.slot_id];
        ensure_slot_vmm_capacity(sl, sl.seq_pos + M);
    }

    const ModelConfig& cfg = weights_->config;
    if (!force_eager && opts_.enable_graphs && !bucket_graphs_.empty()) {
        const uint32_t bucket_w = pick_bucket_width(M);
        BucketGraphEntry* chosen = nullptr;
        for (auto& bg : bucket_graphs_) {
            if (bg.width == bucket_w) {
                chosen = &bg;
                break;
            }
        }
        if (chosen == nullptr || !chosen->exec.valid()) {
            if (err) *err = "Bucket GraphExec missing for width";
            return false;
        }
        populate_bucket_descriptors(bucket_w, tasks);
        chosen->cond_active->set(1u);
        compute_stream_.launch(chosen->exec);
        compute_stream_.synchronize();
    } else {
        if (!execute_window_eager(tasks)) {
            if (err) *err = "Eager window execution failed";
            return false;
        }
    }

    if (out_logits != nullptr) {
        out_logits->resize(M);
        for (uint32_t r = 0u; r < M; ++r) {
            if (tasks[r].want_logits) {
                const float* lp = batch_ws_.logits_out.data() + static_cast<size_t>(r) * cfg.vocab_size;
                (*out_logits)[r].assign(lp, lp + cfg.vocab_size);
            } else {
                (*out_logits)[r].clear();
            }
        }
    }
    if (out_hidden != nullptr) {
        out_hidden->resize(M);
        for (uint32_t r = 0u; r < M; ++r) {
            const float* hp = batch_ws_.h_final.data() + static_cast<size_t>(r) * cfg.dim;
            (*out_hidden)[r].assign(hp, hp + cfg.dim);
        }
    }
    return true;
}

bool NemoChonkBatchEngine::forward_tokens(
    uint32_t            slot_id,
    const int32_t*      tokens,
    uint32_t            num_tokens,
    std::vector<float>* out_last_logits,
    std::vector<float>* out_last_hidden,
    bool                force_eager,
    std::string*        err
) {
    if (!initialized_ || slot_id >= opts_.max_running) {
        if (err) *err = "Invalid engine state or slot_id";
        return false;
    }
    if (num_tokens == 0u) return true;

    auto& sl = slots_[slot_id];
    if (!force_eager && opts_.enable_graphs && num_tokens <= kMaxBatchVerifyRows) {
        std::vector<WindowTokenTask> tasks;
        tasks.reserve(num_tokens);
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            tasks.push_back(WindowTokenTask{slot_id, tokens[i], (i + 1u == num_tokens)});
        }
        std::vector<std::vector<float>> logits_vec;
        std::vector<std::vector<float>> hidden_vec;
        if (!forward_batch_window(tasks, &logits_vec, &hidden_vec, force_eager, err)) return false;
        sl.seq_pos += num_tokens;
        sl.last_logits = logits_vec.back();
        if (out_last_logits) *out_last_logits = std::move(logits_vec.back());
        if (out_last_hidden) *out_last_hidden = std::move(hidden_vec.back());
        return true;
    }

    if (num_tokens <= kMaxBatchVerifyRows) {
        std::vector<WindowTokenTask> tasks;
        tasks.reserve(num_tokens);
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            tasks.push_back(WindowTokenTask{slot_id, tokens[i], (i + 1u == num_tokens)});
        }
        std::vector<std::vector<float>> logits_vec;
        std::vector<std::vector<float>> hidden_vec;
        if (!forward_batch_window(tasks, &logits_vec, &hidden_vec, /*force_eager=*/true, err)) return false;
        sl.seq_pos += num_tokens;
        sl.last_logits = logits_vec.back();
        if (out_last_logits) *out_last_logits = std::move(logits_vec.back());
        if (out_last_hidden) *out_last_hidden = std::move(hidden_vec.back());
        return true;
    }

    // Long sequences execute in dedicated `chunk_size` chunks (`T >= 128` triggers Chunk-64 WY GDP)
    const uint32_t ch_sz = std::max(1u, opts_.chunk_size);
    for (uint32_t off = 0u; off < num_tokens; off += ch_sz) {
        const uint32_t len = std::min(ch_sz, num_tokens - off);
        const bool is_last = (off + len == num_tokens);
        if (!execute_long_prefill_chunk(sl, tokens + off, len, is_last, is_last ? out_last_logits : nullptr, is_last ? out_last_hidden : nullptr)) {
            if (err) *err = "Long prefill chunk failed";
            return false;
        }
    }
    return true;
}

bool NemoChonkBatchEngine::step_continuous_batch(
    BatchStepReport* out_report,
    std::string*     err
) {
    if (!initialized_) {
        if (err) *err = "Engine not initialized";
        return false;
    }
    BatchStepReport rep{};

    std::vector<uint32_t> decode_slots;
    std::vector<uint32_t> short_prompt_slots;
    std::vector<uint32_t> long_prompt_slots;

    // Canonical ascending `slot_id` scan
    for (uint32_t s = 0u; s < opts_.max_running; ++s) {
        const auto& sl = slots_[s];
        if (!sl.active || sl.finished) continue;
        if (sl.prompt_cursor < sl.prompt_tokens.size()) {
            const uint32_t rem = static_cast<uint32_t>(sl.prompt_tokens.size()) - sl.prompt_cursor;
            if (rem <= opts_.short_read_limit) {
                short_prompt_slots.push_back(s);
            } else {
                long_prompt_slots.push_back(s);
            }
        } else if (sl.ready_for_decode) {
            decode_slots.push_back(s);
        }
    }

    if (decode_slots.empty() && short_prompt_slots.empty() && long_prompt_slots.empty()) {
        if (out_report) *out_report = rep;
        return true;
    }

    // Rule 2 & Rule 3:
    // Decode preemption over deep sibling prefills + Short-prompt folding into batched window!
    if (!decode_slots.empty() || !short_prompt_slots.empty()) {
        rep.ran_batched_decode_window = true;
        rep.preempted_long_prefill = !long_prompt_slots.empty();

        std::vector<WindowTokenTask> tasks;
        struct SlotSpan {
            uint32_t slot_id;
            uint32_t last_task_row;
            uint32_t token_count;
            bool     from_short_prompt;
        };
        std::vector<SlotSpan> spans;

        for (uint32_t s = 0u; s < opts_.max_running; ++s) {
            const auto& sl = slots_[s];
            if (!sl.active || sl.finished) continue;

            if (sl.ready_for_decode && sl.prompt_cursor >= sl.prompt_tokens.size()) {
                if (tasks.size() + 1u <= kMaxBatchVerifyRows) {
                    const uint32_t row = static_cast<uint32_t>(tasks.size());
                    tasks.push_back(WindowTokenTask{s, sl.next_decode_token, true});
                    spans.push_back(SlotSpan{s, row, 1u, false});
                }
            } else if (sl.prompt_cursor < sl.prompt_tokens.size()) {
                const uint32_t rem = static_cast<uint32_t>(sl.prompt_tokens.size()) - sl.prompt_cursor;
                if (rem <= opts_.short_read_limit && (tasks.size() + rem <= kMaxBatchVerifyRows)) {
                    for (uint32_t k = 0u; k < rem; ++k) {
                        const bool is_last = (k + 1u == rem);
                        tasks.push_back(WindowTokenTask{s, sl.prompt_tokens[sl.prompt_cursor + k], is_last});
                    }
                    spans.push_back(SlotSpan{s, static_cast<uint32_t>(tasks.size() - 1u), rem, true});
                    ++rep.folded_short_prompt_slots;
                }
            }
        }

        // If every short prompt was > remaining window space and no decode slot existed, fall through to chunked prefill
        if (!tasks.empty()) {
            std::vector<std::vector<float>> logits_vec;
            if (!forward_batch_window(tasks, &logits_vec, nullptr, /*force_eager=*/false, err)) {
                return false;
            }
            rep.active_rows  = static_cast<uint32_t>(tasks.size());
            rep.bucket_width = opts_.enable_graphs ? pick_bucket_width(rep.active_rows) : rep.active_rows;

            const uint32_t V = weights_->config.vocab_size;
            for (const SlotSpan& sp : spans) {
                auto& sl = slots_[sp.slot_id];
                sl.seq_pos += sp.token_count;
                if (sp.from_short_prompt) {
                    sl.prompt_cursor += sp.token_count;
                    ++sl.prefill_chunks_run;
                } else {
                    ++sl.decode_steps_run;
                }
                sl.last_logits = std::move(logits_vec[sp.last_task_row]);
                const int32_t tok = argmax_fp32(sl.last_logits.data(), V);
                if (sl.max_new_tokens > 0u) {
                    sl.generated_tokens.push_back(tok);
                    rep.emitted_tokens.push_back(tok);
                }
                rep.stepped_slots.push_back(sp.slot_id);

                if (sl.max_new_tokens == 0u ||
                    sl.generated_tokens.size() >= sl.max_new_tokens ||
                    tok == sl.eos_token) {
                    sl.finished = true;
                    sl.ready_for_decode = false;
                } else {
                    sl.next_decode_token = tok;
                    sl.ready_for_decode  = true;
                }
            }

            if (out_report) *out_report = std::move(rep);
            return true;
        }
    }

    // Long-prompt chunked execution (`> short_read_limit`), yielding between chunks
    // so any ready decode slots preempt before the next chunk!
    if (!long_prompt_slots.empty()) {
        const uint32_t s = long_prompt_slots.front();
        auto& sl = slots_[s];
        const uint32_t rem = static_cast<uint32_t>(sl.prompt_tokens.size()) - sl.prompt_cursor;
        const uint32_t len = std::min(rem, std::max(1u, opts_.chunk_size));
        const bool is_last_chunk = (len == rem);

        std::vector<float> last_logits;
        if (!execute_long_prefill_chunk(
                sl, sl.prompt_tokens.data() + sl.prompt_cursor, len, is_last_chunk,
                is_last_chunk ? &last_logits : nullptr, nullptr
            )) {
            if (err) *err = "Long prefill chunk execution failed";
            return false;
        }
