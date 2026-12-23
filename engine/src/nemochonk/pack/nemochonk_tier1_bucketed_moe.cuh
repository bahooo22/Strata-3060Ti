// pack: nemochonk_tier1_bucketed_moe.cuh - part 03 of the nemochonk_tier1_accel split. BucketedMoeWorkspace, BucketedShortcutMoE forward
// 1. `BucketedShortcutMoE` Implementation
// -----------------------------------------------------------------------------
void BucketedMoeWorkspace::ensure(
    uint32_t                  max_rows,
    const ModelConfig&        cfg,
    const BucketedMoeOptions& opts
) {
    const size_t mr = max_rows;
    const size_t mp = mr * cfg.experts_top_k;
    if (logits.size() < mr * cfg.n_experts) logits.resize(mr * cfg.n_experts, 0.0f);
    if (topk_ids.size() < mp) topk_ids.resize(mp, 0);
    if (topk_weights.size() < mp) topk_weights.resize(mp, 0.0f);
    if (z_in.size() < mr * cfg.latent_dim) z_in.resize(mr * cfg.latent_dim, 0.0f);
    if (pair_out.size() < mp * cfg.latent_dim) pair_out.resize(mp * cfg.latent_dim, 0.0f);
    if (z_routed.size() < mr * cfg.latent_dim) z_routed.resize(mr * cfg.latent_dim, 0.0f);
    if (z_norm.size() < mr * cfg.latent_dim) z_norm.resize(mr * cfg.latent_dim, 0.0f);
    if (u_routed.size() < mr * cfg.dim) u_routed.resize(mr * cfg.dim, 0.0f);
    if (sh_hidden.size() < mr * cfg.shared_hidden_dim) sh_hidden.resize(mr * cfg.shared_hidden_dim, 0.0f);
    if (u_shared.size() < mr * cfg.dim) u_shared.resize(mr * cfg.dim, 0.0f);
    if (host_partial.size() < mr * cfg.latent_dim) host_partial.resize(mr * cfg.latent_dim, 0.0f);

    const uint32_t tm = std::max(1u, std::min(opts.tile_m, std::max(1u, max_rows)));
    const uint32_t th = std::max(128u, std::min(opts.tile_h, std::max(128u, cfg.expert_hidden_dim)));
    if (tile_hidden.size() < static_cast<size_t>(tm) * th) tile_hidden.resize(static_cast<size_t>(tm) * th, 0.0f);
    if (tile_y.size() < static_cast<size_t>(tm) * cfg.latent_dim) tile_y.resize(static_cast<size_t>(tm) * cfg.latent_dim, 0.0f);
    if (tile_q8_g32.size() < static_cast<size_t>(tm) * ((th + 31u) / 32u)) {
        tile_q8_g32.resize(static_cast<size_t>(tm) * ((th + 31u) / 32u));
    }
    if (tile_q8_g64.size() < static_cast<size_t>(tm) * ((th + 63u) / 64u)) {
        tile_q8_g64.resize(static_cast<size_t>(tm) * ((th + 63u) / 64u));
    }
    const size_t scratch_n = std::max<size_t>(cfg.latent_dim, th);
    if (w_row_scratch.size() < scratch_n) w_row_scratch.resize(scratch_n, 0.0f);
    if (tile_nz_mask.size() < static_cast<size_t>(tm) * ((th + 127u) / 128u)) {
        tile_nz_mask.resize(static_cast<size_t>(tm) * ((th + 127u) / 128u), 0u);
    }
}

void BucketedShortcutMoE::build_expert_buckets(
    const int32_t*     topk_ids,
    const float*       topk_weights,
    uint32_t           M,
    uint32_t           top_k_stride,
    uint32_t           active_top_k,
    uint32_t           n_experts,
    const uint8_t*     active_mask,
    ExpertBucketTable& out_table
) noexcept {
    out_table.num_rows                = M;
    out_table.n_experts               = n_experts;
    out_table.top_k                   = active_top_k;
    out_table.total_token_expert_hits = 0u;
    out_table.active_experts          = 0u;
    out_table.expert_counts.assign(n_experts, 0u);
    out_table.expert_offsets.assign(static_cast<size_t>(n_experts) + 1u, 0u);

    if (topk_ids == nullptr || topk_weights == nullptr || M == 0u || n_experts == 0u) {
        out_table.bucket_items.clear();
        return;
    }

    // Pass 1: Counting histogram per expert
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) continue;
        for (uint32_t r = 0u; r < active_top_k; ++r) {
            const int32_t eid = topk_ids[static_cast<size_t>(m) * top_k_stride + r];
            if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
                ++out_table.expert_counts[static_cast<uint32_t>(eid)];
                ++out_table.total_token_expert_hits;
            }
        }
    }

    // Pass 2: Exclusive prefix scan -> CSR `expert_offsets[n_experts + 1]`
    uint32_t running = 0u;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        out_table.expert_offsets[e] = running;
        const uint32_t c = out_table.expert_counts[e];
        if (c > 0u) {
            ++out_table.active_experts;
            running += c;
        }
    }
    out_table.expert_offsets[n_experts] = running;
    out_table.bucket_items.resize(running);

    // Pass 3: Scatter `(row_idx, route_slot, gate_weight)` into CSR buckets
    std::vector<uint32_t> write_cursor = out_table.expert_offsets;
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) continue;
        for (uint32_t r = 0u; r < active_top_k; ++r) {
            const size_t  idx = static_cast<size_t>(m) * top_k_stride + r;
            const int32_t eid = topk_ids[idx];
            if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
                const uint32_t dst = write_cursor[static_cast<uint32_t>(eid)]++;
                out_table.bucket_items[dst] = BucketItem{m, r, topk_weights[idx]};
            }
        }
    }
}

BucketedMoeTelemetry BucketedShortcutMoE::forward_prerouted(
    gpu::Stream&              compute_stream,
    gpu::Stream*              aux_stream,
    const ModelConfig&        cfg,
    const MoeLayerParams&     params,
    uint32_t                  moe_slot,
    const float*              x_sc,
    const float*              x_shared,
    const int32_t*            topk_ids,
    const float*              topk_weights,
    float*                    u_ffn,
    BucketedMoeWorkspace&     ws,
    uint32_t                  M,
    const BucketedMoeOptions& opts,
    JoinWord*                 join_word,
    uint64_t*                 epoch_counter,
    const uint8_t*            active_mask,
    const uint8_t*            e8p_table,
    const CodecOps*           codec_ops,
    const TierDispatchHook*   tier_hook
) {
    BucketedMoeTelemetry telem{};
    if (M == 0u || u_ffn == nullptr) return telem;
    ws.ensure(M, cfg, opts);

    const uint8_t* e8p = e8p_table ? e8p_table : &default_e8p_table()[0][0];
    const uint32_t top_k = std::min(cfg.experts_top_k, cfg.n_experts);
    const uint32_t tile_m = std::max(1u, opts.tile_m);

    // Build CSR bucket table deterministically
    BucketedShortcutMoE::build_expert_buckets(
        topk_ids, topk_weights, M, cfg.experts_top_k, top_k, cfg.n_experts, active_mask, ws.buckets
    );

    uint32_t active_rows = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask == nullptr || active_mask[m] != 0u) ++active_rows;
    }
    telem.active_rows             = active_rows;
    telem.total_token_expert_hits = ws.buckets.total_token_expert_hits;
    telem.unique_experts_hit      = ws.buckets.active_experts;

    // Optional concurrent SharedExpert overlap on `aux_stream`
    gpu::Event ev_shared_start;
    gpu::Event ev_shared_done;
    const bool run_shared_async = (aux_stream != nullptr && opts.compute_shared_concurrently);
    if (run_shared_async) {
        compute_stream.record(ev_shared_start);
        aux_stream->wait_event(ev_shared_start);
        aux_stream->enqueue([=, &cfg, &params, &ws]() {
            compute_shared_expert_rows(
                cfg, params, x_shared, M, active_mask, e8p, codec_ops,
                ws.sh_hidden.data(), ws.u_shared.data()
            );
        });
        aux_stream->record(ev_shared_done);
    }

    BucketedMoeTelemetry* telem_ptr = &telem;
    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim        = cfg.dim;
        const uint32_t latent_dim = cfg.latent_dim;
        const uint32_t n_experts  = cfg.n_experts;
        const uint32_t exp_hid    = cfg.expert_hidden_dim;
        const float    clamp      = cfg.clamp_scale;
        const bool     has_down   = !params.down_proj.empty();

        // 1) `z_in = x_sc @ down_proj^T`
        for (uint32_t m = 0u; m < M; ++m) {
            float* zm = ws.z_in.data() + static_cast<size_t>(m) * latent_dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(zm, latent_dim, 0.0f);
                continue;
            }
            const float* xm = x_sc + static_cast<size_t>(m) * dim;
            if (has_down) {
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    zm[d] = quantized_dot_row(params.down_proj, d, xm, e8p, codec_ops);
                }
            } else {
                const uint32_t copy_n = std::min(dim, latent_dim);
                std::copy_n(xm, copy_n, zm);
                if (copy_n < latent_dim) std::fill(zm + copy_n, zm + latent_dim, 0.0f);
            }
        }

        // 2) Optional tiering slab prepare hook
        const uint8_t* const* tiered_slabs = nullptr;
        if (tier_hook != nullptr && tier_hook->prepare_experts_fn != nullptr) {
            tiered_slabs = tier_hook->prepare_experts_fn(
                tier_hook->ctx, moe_slot, M, topk_ids, top_k, nullptr
            );
        }

        std::vector<int32_t> host_tok_idx;
        std::vector<int32_t> host_exp_id;
        std::vector<float>   host_w;

        // 3) Process each non-empty CSR expert bucket in `tile_m`-batched tiles
        for (uint32_t e = 0u; e < n_experts; ++e) {
            const uint32_t beg = ws.buckets.expert_offsets[e];
            const uint32_t end = ws.buckets.expert_offsets[e + 1u];
            const uint32_t cnt = end - beg;
            if (cnt == 0u) continue;

            QuantizedMatrix w1_view;
            QuantizedMatrix w2_view;
            const QuantizedMatrix* w1_ptr = nullptr;
            const QuantizedMatrix* w2_ptr = nullptr;
            bool apply_w1_fwht = false;
            bool apply_w2_fwht = false;

            const bool has_entry = (e < params.expert_entries.size());
            if (tiered_slabs != nullptr && tiered_slabs[e] != nullptr && has_entry) {
                const StrataExpertEntryV11& ent = params.expert_entries[e];
                w1_view = QuantizedMatrix::from_external(
                    exp_hid, latent_dim, ent.w1_code_id, tiered_slabs[e], ent.w1_fwht128()
                );
                w2_view = QuantizedMatrix::from_external(
                    latent_dim, exp_hid, ent.w2_code_id, tiered_slabs[e] + ent.w2_offset, ent.w2_fwht128()
                );
                w1_ptr = &w1_view;
                w2_ptr = &w2_view;
                apply_w1_fwht = ent.w1_fwht128();
                apply_w2_fwht = ent.w2_fwht128();
            } else if (e < params.expert_w1.size() && e < params.expert_w2.size() &&
                       !params.expert_w1[e].empty() && !params.expert_w2[e].empty()) {
                w1_ptr = &params.expert_w1[e];
                w2_ptr = &params.expert_w2[e];
                apply_w1_fwht = has_entry ? params.expert_entries[e].w1_fwht128() : w1_ptr->fwht128;
                apply_w2_fwht = has_entry ? params.expert_entries[e].w2_fwht128() : w2_ptr->fwht128;
            }

            if (w1_ptr == nullptr || w2_ptr == nullptr) {
                ++telem_ptr->cpu_miss_expert_loads;
                ++telem_ptr->unique_expert_loads;
                for (uint32_t k = beg; k < end; ++k) {
                    const BucketItem& it = ws.buckets.bucket_items[k];
                    host_tok_idx.push_back(static_cast<int32_t>(it.row_idx));
                    host_exp_id.push_back(static_cast<int32_t>(e));
                    host_w.push_back(it.gate_weight);
                    const size_t pair_idx = static_cast<size_t>(it.row_idx) * cfg.experts_top_k + it.route_slot;
                    std::fill_n(ws.pair_out.data() + pair_idx * latent_dim, latent_dim, 0.0f);
                }
                continue;
            }

            for (uint32_t off = beg; off < end; off += tile_m) {
                const uint32_t m_cur = std::min(tile_m, end - off);
                ++telem_ptr->gpu_expert_loads;
                ++telem_ptr->unique_expert_loads;
                execute_expert_tile_fused(
                    *w1_ptr, *w2_ptr, apply_w1_fwht, apply_w2_fwht,
                    latent_dim, exp_hid, clamp, opts.tile_h,
                    ws.z_in.data(), ws.buckets.bucket_items.data() + off, m_cur,
                    opts, e8p, codec_ops, ws, ws.pair_out.data(), cfg.experts_top_k, *telem_ptr
                );
            }
        }

        // 4) CPU `JoinWord` miss split for any non-resident experts
        std::fill_n(ws.host_partial.data(), static_cast<size_t>(M) * latent_dim, 0.0f);
        if (!host_tok_idx.empty() && tier_hook != nullptr && tier_hook->dispatch_host_experts_fn != nullptr) {
            JoinWord  local_join;
            JoinWord* jw = join_word ? join_word : &local_join;
            const uint64_t next_epoch = epoch_counter ? (++(*epoch_counter)) : 1ull;
            jw->arm(1u);
            tier_hook->dispatch_host_experts_fn(
                tier_hook->ctx,
                moe_slot,
                static_cast<uint32_t>(host_tok_idx.size()),
                host_tok_idx.data(),
                host_exp_id.data(),
                host_w.data(),
                ws.z_in.data(),
                ws.host_partial.data(),
                latent_dim,
                exp_hid,
                jw,
                next_epoch
            );
            jw->wait_epoch(next_epoch);
        }

        if (!run_shared_async) {
            compute_shared_expert_rows(
                cfg, params, x_shared, M, active_mask, e8p, codec_ops,
                ws.sh_hidden.data(), ws.u_shared.data()
            );
        }
    });

    if (run_shared_async) {
        compute_stream.wait_event(ev_shared_done);
    }

    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        finalize_moe_combine_rows(
            cfg, params, M, top_k, cfg.experts_top_k, topk_weights,
            ws.pair_out.data(), ws.host_partial.data(), ws.u_shared.data(),
            active_mask, e8p, codec_ops,
            ws.z_routed.data(), ws.z_norm.data(), ws.u_routed.data(), u_ffn
        );
    });

    return telem;
}

BucketedMoeTelemetry BucketedShortcutMoE::forward(
    gpu::Stream&              compute_stream,
    gpu::Stream*              aux_stream,
    const ModelConfig&        cfg,
    const MoeLayerParams&     params,
    uint32_t                  moe_slot,
    const float*              x_sc,
    const float*              x_shared,
    float*                    u_ffn,
    BucketedMoeWorkspace&     ws,
    uint32_t                  M,
    const BucketedMoeOptions& opts,
    JoinWord*                 join_word,
    uint64_t*                 epoch_counter,
    const uint8_t*            active_mask,
    const uint8_t*            e8p_table,
    const CodecOps*           codec_ops,
    const TierDispatchHook*   tier_hook
) {
    if (M == 0u || u_ffn == nullptr) return BucketedMoeTelemetry{};
    ws.ensure(M, cfg, opts);
    const uint8_t* e8p = e8p_table ? e8p_table : &default_e8p_table()[0][0];

    // Normalized Sigmoid Top-K routing on `x_sc`
    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim       = cfg.dim;
        const uint32_t n_experts = cfg.n_experts;
        const uint32_t top_k     = std::min(cfg.experts_top_k, n_experts);
        const float    routed_sc = cfg.routed_scale;

        std::vector<float>    p_raw(n_experts, 0.0f);
        std::vector<uint32_t> order(n_experts, 0u);

        for (uint32_t m = 0u; m < M; ++m) {
            int32_t* ids_m = ws.topk_ids.data()     + static_cast<size_t>(m) * cfg.experts_top_k;
            float*   w_m   = ws.topk_weights.data() + static_cast<size_t>(m) * cfg.experts_top_k;
            float*   l_m   = ws.logits.data()       + static_cast<size_t>(m) * n_experts;

            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(ids_m, cfg.experts_top_k, 0);
                std::fill_n(w_m, cfg.experts_top_k, 0.0f);
                std::fill_n(l_m, n_experts, 0.0f);
                continue;
            }

            const float* xm = x_sc + static_cast<size_t>(m) * dim;
            for (uint32_t e = 0u; e < n_experts; ++e) {
                const float z = quantized_dot_row(params.gate, e, xm, e8p, codec_ops);
                l_m[e]   = z;
                p_raw[e] = sigmoid_f32(z);
                order[e] = e;
            }

            auto score_of = [&](uint32_t e) noexcept -> float {
                const float bias = (e < params.router_biases.size()) ? params.router_biases[e] : 0.0f;
                return p_raw[e] + bias;
            };

            std::partial_sort(
                order.begin(),
                order.begin() + static_cast<ptrdiff_t>(top_k),
                order.end(),
                [&](uint32_t a, uint32_t b) {
                    const float sa = score_of(a);
                    const float sb = score_of(b);
                    if (sa != sb) return sa > sb;
                    return a < b;
                }
            );

            float p_sum = 0.0f;
            for (uint32_t r = 0u; r < top_k; ++r) {
                p_sum += p_raw[order[r]];
            }
            const float norm_scale = routed_sc / (p_sum + 1e-20f);
            for (uint32_t r = 0u; r < top_k; ++r) {
                const uint32_t e = order[r];
                ids_m[r] = static_cast<int32_t>(e);
                w_m[r]   = p_raw[e] * norm_scale;
            }
            for (uint32_t r = top_k; r < cfg.experts_top_k; ++r) {
                ids_m[r] = 0;
                w_m[r]   = 0.0f;
            }
        }
    });

    if (!compute_stream.is_capturing()) {
        compute_stream.synchronize();
    }
    return forward_prerouted(
        compute_stream, aux_stream, cfg, params, moe_slot,
        x_sc, x_shared, ws.topk_ids.data(), ws.topk_weights.data(),
        u_ffn, ws, M, opts, join_word, epoch_counter, active_mask, e8p, codec_ops, tier_hook
    );
}

BucketedMoeTelemetry BucketedShortcutMoE::forward_unbucketed_reference(
    const ModelConfig&        cfg,
    const MoeLayerParams&     params,
    uint32_t                  moe_slot,
    const float*              x_sc,
    const float*              x_shared,
    const int32_t*            topk_ids,
    const float*              topk_weights,
    float*                    u_ffn,
    uint32_t                  M,
    const BucketedMoeOptions& opts,
    const uint8_t*            active_mask,
    const uint8_t*            e8p_table,
    const CodecOps*           codec_ops,
    const TierDispatchHook*   tier_hook
) {
    BucketedMoeTelemetry telem{};
    if (M == 0u || u_ffn == nullptr) return telem;

    const uint8_t* e8p       = e8p_table ? e8p_table : &default_e8p_table()[0][0];
    const uint32_t dim       = cfg.dim;
    const uint32_t latent    = cfg.latent_dim;
    const uint32_t n_experts = cfg.n_experts;
    const uint32_t top_k     = std::min(cfg.experts_top_k, n_experts);
    const uint32_t exp_hid   = cfg.expert_hidden_dim;
    const bool     has_down  = !params.down_proj.empty();

    BucketedMoeWorkspace ws;
    BucketedMoeOptions single_opts = opts;
    single_opts.tile_m = 1u;
    ws.ensure(M, cfg, single_opts);

    for (uint32_t m = 0u; m < M; ++m) {
        float* zm = ws.z_in.data() + static_cast<size_t>(m) * latent;
        if (active_mask != nullptr && active_mask[m] == 0u) {
            std::fill_n(zm, latent, 0.0f);
            continue;
        }
        ++telem.active_rows;
        const float* xm = x_sc + static_cast<size_t>(m) * dim;
        if (has_down) {
            for (uint32_t d = 0u; d < latent; ++d) {
                zm[d] = quantized_dot_row(params.down_proj, d, xm, e8p, codec_ops);
            }
        } else {
            const uint32_t copy_n = std::min(dim, latent);
            std::copy_n(xm, copy_n, zm);
            if (copy_n < latent) std::fill(zm + copy_n, zm + latent, 0.0f);
        }
    }

    const uint8_t* const* tiered_slabs = nullptr;
    if (tier_hook != nullptr && tier_hook->prepare_experts_fn != nullptr) {
        tiered_slabs = tier_hook->prepare_experts_fn(
            tier_hook->ctx, moe_slot, M, topk_ids, top_k, nullptr
        );
    }

    std::vector<int32_t> host_tok_idx;
    std::vector<int32_t> host_exp_id;
    std::vector<float>   host_w;
    std::vector<uint8_t> seen_experts(n_experts, 0u);

    // Unbucketed per-(m, r) processing: loads expert weights separately for every single hit
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) continue;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const size_t  pr  = static_cast<size_t>(m) * cfg.experts_top_k + r;
            const int32_t eid = topk_ids[pr];
            if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
            const uint32_t e = static_cast<uint32_t>(eid);

            ++telem.total_token_expert_hits;
            if (seen_experts[e] == 0u) {
                seen_experts[e] = 1u;
                ++telem.unique_experts_hit;
            }

            QuantizedMatrix w1_view;
            QuantizedMatrix w2_view;
            const QuantizedMatrix* w1_ptr = nullptr;
            const QuantizedMatrix* w2_ptr = nullptr;
            bool apply_w1_fwht = false;
            bool apply_w2_fwht = false;
            const bool has_entry = (e < params.expert_entries.size());

            if (tiered_slabs != nullptr && tiered_slabs[e] != nullptr && has_entry) {
                const StrataExpertEntryV11& ent = params.expert_entries[e];
                w1_view = QuantizedMatrix::from_external(exp_hid, latent, ent.w1_code_id, tiered_slabs[e], ent.w1_fwht128());
                w2_view = QuantizedMatrix::from_external(latent, exp_hid, ent.w2_code_id, tiered_slabs[e] + ent.w2_offset, ent.w2_fwht128());
                w1_ptr = &w1_view;
                w2_ptr = &w2_view;
                apply_w1_fwht = ent.w1_fwht128();
                apply_w2_fwht = ent.w2_fwht128();
            } else if (e < params.expert_w1.size() && e < params.expert_w2.size() &&
                       !params.expert_w1[e].empty() && !params.expert_w2[e].empty()) {
                w1_ptr = &params.expert_w1[e];
                w2_ptr = &params.expert_w2[e];
                apply_w1_fwht = has_entry ? params.expert_entries[e].w1_fwht128() : w1_ptr->fwht128;
                apply_w2_fwht = has_entry ? params.expert_entries[e].w2_fwht128() : w2_ptr->fwht128;
            }

            if (w1_ptr == nullptr || w2_ptr == nullptr) {
                ++telem.cpu_miss_expert_loads;
                ++telem.unique_expert_loads;
                host_tok_idx.push_back(static_cast<int32_t>(m));
                host_exp_id.push_back(static_cast<int32_t>(e));
                host_w.push_back(topk_weights[pr]);
                std::fill_n(ws.pair_out.data() + pr * latent, latent, 0.0f);
                continue;
            }

            ++telem.gpu_expert_loads;
            ++telem.unique_expert_loads;
            const BucketItem single_item{m, r, topk_weights[pr]};
            execute_expert_tile_fused(
                *w1_ptr, *w2_ptr, apply_w1_fwht, apply_w2_fwht,
                latent, exp_hid, cfg.clamp_scale, single_opts.tile_h,
                ws.z_in.data(), &single_item, 1u,
                single_opts, e8p, codec_ops, ws, ws.pair_out.data(), cfg.experts_top_k, telem
            );
        }
    }

    std::fill_n(ws.host_partial.data(), static_cast<size_t>(M) * latent, 0.0f);
    if (!host_tok_idx.empty() && tier_hook != nullptr && tier_hook->dispatch_host_experts_fn != nullptr) {
        JoinWord jw;
        jw.arm(1u);
        tier_hook->dispatch_host_experts_fn(
            tier_hook->ctx, moe_slot,
            static_cast<uint32_t>(host_tok_idx.size()),
            host_tok_idx.data(), host_exp_id.data(), host_w.data(),
            ws.z_in.data(), ws.host_partial.data(), latent, exp_hid, &jw, 1ull
        );
        jw.wait_epoch(1ull);
    }

    compute_shared_expert_rows(
        cfg, params, x_shared, M, active_mask, e8p, codec_ops,
        ws.sh_hidden.data(), ws.u_shared.data()
    );
    finalize_moe_combine_rows(
        cfg, params, M, top_k, cfg.experts_top_k, topk_weights,
        ws.pair_out.data(), ws.host_partial.data(), ws.u_shared.data(),
        active_mask, e8p, codec_ops,
        ws.z_routed.data(), ws.z_norm.data(), ws.u_routed.data(), u_ffn
    );

    return telem;
}

// -----------------------------------------------------------------------------
// 2. `TwoStageDsaIndexer` Implementation
