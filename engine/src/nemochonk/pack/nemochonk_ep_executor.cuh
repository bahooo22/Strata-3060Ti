// pack: nemochonk_ep_executor.cuh - part 05 of the nemochonk_ep_multigpu split. EpShortcutMoEExecutor: shared expert shards, forward_layer
// -----------------------------------------------------------------------------
bool EpShortcutMoEExecutor::build_shared_expert_shards(std::string* err) {
    const uint32_t W = plan_.world_size;
    const uint32_t L = cfg_.n_moe_layers;
    const uint32_t dim = cfg_.dim;
    const uint32_t sh_hid = cfg_.shared_hidden_dim;
    const uint8_t* e8p = e8p_table_ ? e8p_table_ : builtin_fallback_e8p_table().data();

    layer_shards_.clear();
    layer_shards_.resize(L);

    telemetry_.per_rank_shared_weight_bytes.assign(W, 0ull);
    telemetry_.total_shared_weight_bytes = 0ull;

    for (uint32_t m = 0u; m < L; ++m) {
        const MoeLayerParams& mp = (*moe_layers_)[m];
        auto& ls = layer_shards_[m];
        ls.shared_by_rank.resize(W);

        if (mp.shared_w1.empty() || mp.shared_w2.empty() || sh_hid == 0u) {
            continue;
        }
        if (mp.shared_w1.rows != sh_hid || mp.shared_w1.cols != dim ||
            mp.shared_w2.rows != dim || mp.shared_w2.cols != sh_hid) {
            if (err) *err = "SharedExpert matrix shape mismatch in layer " + std::to_string(m);
            return false;
        }

        const uint32_t base = sh_hid / W;
        const uint32_t rem  = sh_hid % W;
        uint32_t cursor = 0u;

        std::vector<float> tmp_row(sh_hid, 0.0f);

        for (uint32_t p = 0u; p < W; ++p) {
            auto& sh = ls.shared_by_rank[p];
            sh.col_begin = cursor;
            sh.col_count = base + ((p < rem) ? 1u : 0u);
            cursor += sh.col_count;
            if (sh.col_count == 0u) {
                continue;
            }

            // 1) Row-slice `shared_w1 [sh_hid, dim]` -> `[col_count, dim]`
            if (mp.shared_w1.code_id == CODEC_MXFP4) {
                sh.w1_shard.rows    = sh.col_count;
                sh.w1_shard.cols    = dim;
                sh.w1_shard.code_id = CODEC_MXFP4;
                sh.w1_shard.fwht128 = mp.shared_w1.fwht128;
                const size_t k_half = dim / 2u;
                const size_t k_blk  = dim / 32u;
                const size_t p0_bytes = static_cast<size_t>(sh.col_count) * k_half;
                const size_t p1_bytes = static_cast<size_t>(sh.col_count) * k_blk;
                sh.w1_shard.storage.resize(p0_bytes + p1_bytes);
                const uint8_t* src_p0 = mp.shared_w1.data() + static_cast<size_t>(sh.col_begin) * k_half;
                const uint8_t* src_p1 = mp.shared_w1.data() + static_cast<size_t>(sh_hid) * k_half +
                                        static_cast<size_t>(sh.col_begin) * k_blk;
                std::memcpy(sh.w1_shard.storage.data(), src_p0, p0_bytes);
                std::memcpy(sh.w1_shard.storage.data() + p0_bytes, src_p1, p1_bytes);
            } else {
                const size_t row_bytes = encoded_matrix_bytes(1u, dim, mp.shared_w1.code_id);
                sh.w1_shard = QuantizedMatrix::from_external(
                    sh.col_count, dim, mp.shared_w1.code_id,
                    mp.shared_w1.data() + static_cast<size_t>(sh.col_begin) * row_bytes,
                    mp.shared_w1.fwht128
                );
            }

            // 2) Column-slice `shared_w2 [dim, sh_hid]` -> `[dim, col_count]`
            const uint8_t w2_code = mp.shared_w2.code_id;
            const bool exact_aligned =
                (w2_code == CODEC_F32) ||
                (w2_code == CODEC_BF16) ||
                (w2_code == CODEC_MXFP4 && (sh.col_begin % 32u) == 0u && (sh.col_count % 32u) == 0u) ||
                ((sh.col_begin % kSuperblockWeights) == 0u && (sh.col_count % kSuperblockWeights) == 0u);

            if (exact_aligned) {
                sh.w2_shard.rows    = dim;
                sh.w2_shard.cols    = sh.col_count;
                sh.w2_shard.code_id = w2_code;
                sh.w2_shard.fwht128 = mp.shared_w2.fwht128;

                if (w2_code == CODEC_F32 || w2_code == CODEC_BF16) {
                    const size_t elem_b = (w2_code == CODEC_F32) ? 4u : 2u;
                    const size_t src_stride = static_cast<size_t>(sh_hid) * elem_b;
                    const size_t dst_stride = static_cast<size_t>(sh.col_count) * elem_b;
                    sh.w2_shard.storage.resize(static_cast<size_t>(dim) * dst_stride);
                    for (uint32_t i = 0u; i < dim; ++i) {
                        std::memcpy(
                            sh.w2_shard.storage.data() + static_cast<size_t>(i) * dst_stride,
                            mp.shared_w2.data() + static_cast<size_t>(i) * src_stride + static_cast<size_t>(sh.col_begin) * elem_b,
                            dst_stride
                        );
                    }
                } else if (w2_code == CODEC_MXFP4) {
                    const size_t src_half = sh_hid / 2u;
                    const size_t src_blk  = sh_hid / 32u;
                    const size_t dst_half = sh.col_count / 2u;
                    const size_t dst_blk  = sh.col_count / 32u;
                    const size_t p0_bytes = static_cast<size_t>(dim) * dst_half;
                    const size_t p1_bytes = static_cast<size_t>(dim) * dst_blk;
                    sh.w2_shard.storage.resize(p0_bytes + p1_bytes);
                    const uint8_t* src_p0 = mp.shared_w2.data();
                    const uint8_t* src_p1 = mp.shared_w2.data() + static_cast<size_t>(dim) * src_half;
                    for (uint32_t i = 0u; i < dim; ++i) {
                        std::memcpy(
                            sh.w2_shard.storage.data() + static_cast<size_t>(i) * dst_half,
                            src_p0 + static_cast<size_t>(i) * src_half + (sh.col_begin / 2u),
                            dst_half
                        );
                        std::memcpy(
                            sh.w2_shard.storage.data() + p0_bytes + static_cast<size_t>(i) * dst_blk,
                            src_p1 + static_cast<size_t>(i) * src_blk + (sh.col_begin / 32u),
                            dst_blk
                        );
                    }
                } else {
                    const uint32_t bs = codec_bytes_per_256(w2_code);
                    const size_t src_sb_row = sh_hid / kSuperblockWeights;
                    const size_t dst_sb_row = sh.col_count / kSuperblockWeights;
                    const size_t sb_off     = sh.col_begin / kSuperblockWeights;
                    const size_t dst_row_b  = dst_sb_row * bs;
                    sh.w2_shard.storage.resize(static_cast<size_t>(dim) * dst_row_b);
                    for (uint32_t i = 0u; i < dim; ++i) {
                        std::memcpy(
                            sh.w2_shard.storage.data() + static_cast<size_t>(i) * dst_row_b,
                            mp.shared_w2.data() + (static_cast<size_t>(i) * src_sb_row + sb_off) * bs,
                            dst_row_b
                        );
                    }
                }
            } else {
                // Sub-superblock fallback for tiny non-256-aligned test fixtures
                sh.w2_shard.rows    = dim;
                sh.w2_shard.cols    = sh.col_count;
                sh.w2_shard.code_id = CODEC_F32;
                sh.w2_shard.storage.resize(static_cast<size_t>(dim) * sh.col_count * sizeof(float));
                float* dst_f = reinterpret_cast<float*>(sh.w2_shard.storage.data());
                for (uint32_t i = 0u; i < dim; ++i) {
                    builtin_dequantize_matrix_row(mp.shared_w2, i, tmp_row.data(), e8p);
                    std::memcpy(
                        dst_f + static_cast<size_t>(i) * sh.col_count,
                        tmp_row.data() + sh.col_begin,
                        static_cast<size_t>(sh.col_count) * sizeof(float)
                    );
                }
            }

            sh.shard_bytes =
                encoded_matrix_bytes(sh.w1_shard.rows, sh.w1_shard.cols, sh.w1_shard.code_id) +
                encoded_matrix_bytes(sh.w2_shard.rows, sh.w2_shard.cols, sh.w2_shard.code_id);
            telemetry_.per_rank_shared_weight_bytes[p] += sh.shard_bytes;
            telemetry_.total_shared_weight_bytes       += sh.shard_bytes;
        }
    }

    return true;
}

bool EpShortcutMoEExecutor::init(
    const ModelConfig&                 cfg,
    const std::vector<MoeLayerParams>& moe_layers,
    const EpClusterPlan&               plan,
    const EpTransportOptions&          transport_opts,
    const uint8_t*                     e8p_table,
    const CodecOps*                    codec_ops,
    std::string*                       err
) {
    initialized_ = false;
    if (!plan.ok) {
        if (err) *err = "EpClusterPlan is invalid: " + plan.error;
        return false;
    }
    if (moe_layers.size() != cfg.n_moe_layers) {
        if (err) *err = "moe_layers size does not match cfg.n_moe_layers";
        return false;
    }
    if (plan.n_moe_layers != cfg.n_moe_layers || plan.n_experts != cfg.n_experts) {
        if (err) *err = "EpClusterPlan topology does not match ModelConfig";
        return false;
    }
    if (transport_opts.world_size != plan.world_size) {
        if (err) *err = "transport_opts.world_size does not match plan.world_size";
        return false;
    }

    cfg_        = cfg;
    moe_layers_ = &moe_layers;
    plan_       = plan;

    if (e8p_table != nullptr) {
        std::memcpy(e8p_storage_.data(), e8p_table, 2048u);
        e8p_table_ = e8p_storage_.data();
    } else {
        const auto& def = builtin_fallback_e8p_table();
        std::memcpy(e8p_storage_.data(), def.data(), 2048u);
        e8p_table_ = e8p_storage_.data();
    }

    if (codec_ops != nullptr) {
        codec_ops_     = *codec_ops;
        has_codec_ops_ = true;
    } else {
        codec_ops_     = CodecOps{};
        has_codec_ops_ = false;
    }

    EpTransportOptions topts = transport_opts;
    topts.dim        = cfg_.dim;
    topts.latent_dim = cfg_.latent_dim;
    if (topts.max_rows == 0u) {
        topts.max_rows = kMaxBatchVerifyRows;
    }
    if (!transport_.init(topts, err)) {
        return false;
    }

    const uint32_t max_r = topts.max_rows;
    const uint32_t W     = plan_.world_size;
    const uint32_t top_k = std::min(cfg_.experts_top_k, cfg_.n_experts);

    router_logits_.assign(static_cast<size_t>(max_r) * cfg_.n_experts, 0.0f);
    topk_ids_.assign(static_cast<size_t>(max_r) * top_k, 0);
    topk_weights_.assign(static_cast<size_t>(max_r) * top_k, 0.0f);
    z_in_.assign(static_cast<size_t>(max_r) * cfg_.latent_dim, 0.0f);
    z_routed_.assign(static_cast<size_t>(max_r) * cfg_.latent_dim, 0.0f);
    z_norm_.assign(static_cast<size_t>(max_r) * cfg_.latent_dim, 0.0f);
    u_routed_.assign(static_cast<size_t>(max_r) * cfg_.dim, 0.0f);
    u_shared_.assign(static_cast<size_t>(max_r) * cfg_.dim, 0.0f);
    packed_bitmap_.assign((static_cast<size_t>(max_r) * W + 7u) / 8u, 0u);
    row_rank_masks_.assign(max_r, 0u);

    const uint32_t max_sh_per_rank = (cfg_.shared_hidden_dim + W - 1u) / W;
    rank_sh_hidden_.resize(W);
    rank_exp_hidden_.resize(W);
    rank_exp_out_.resize(W);
    for (uint32_t p = 0u; p < W; ++p) {
        rank_sh_hidden_[p].assign(static_cast<size_t>(max_r) * max_sh_per_rank, 0.0f);
        rank_exp_hidden_[p].assign(static_cast<size_t>(max_r) * cfg_.expert_hidden_dim, 0.0f);
        rank_exp_out_[p].assign(static_cast<size_t>(max_r) * top_k * cfg_.latent_dim, 0.0f);
    }

    if (!build_shared_expert_shards(err)) {
        return false;
    }

    reset_telemetry();
    initialized_ = true;
    return true;
}

bool EpShortcutMoEExecutor::init(
    const NemoChonkModelWeights& weights,
    const EpClusterPlan&         plan,
    const EpTransportOptions&    transport_opts,
    const CodecOps*              codec_ops,
    std::string*                 err
) {
    const uint8_t* e8p = weights.e8p_tables.size() == 2048u ? weights.e8p_tables.data() : nullptr;
    return init(weights.config, weights.moe_layers, plan, transport_opts, e8p, codec_ops, err);
}

void EpShortcutMoEExecutor::reset_telemetry() noexcept {
    const uint32_t W = plan_.world_size ? plan_.world_size : 1u;
    const auto saved_shared_bytes = telemetry_.per_rank_shared_weight_bytes;
    const uint64_t saved_total_sh = telemetry_.total_shared_weight_bytes;

    telemetry_ = EpExecutorTelemetry{};
    telemetry_.world_size                 = W;
    telemetry_.transport_kind             = transport_.options().transport_kind;
    telemetry_.latent_precision           = transport_.options().latent_precision;
    telemetry_.shared_precision           = transport_.options().shared_precision;
    telemetry_.zero_pcie_miss_all_vram    = plan_.zero_pcie_miss_all_vram;
    telemetry_.per_rank_hit_counts.assign(W, 0ull);
    telemetry_.per_rank_shared_weight_bytes = saved_shared_bytes;
    telemetry_.total_shared_weight_bytes    = saved_total_sh;
}

bool EpShortcutMoEExecutor::forward_layer(
    uint32_t        moe_slot,
    const float*    x_sc,
    const float*    x_shared,
    float*          u_ffn,
    uint32_t        M,
    const uint8_t*  active_mask,
    EpLayerMetrics* out_metrics,
    std::string*    err
) {
    if (!initialized_) {
        if (err) *err = "EpShortcutMoEExecutor is not initialized";
        return false;
    }
    if (moe_slot >= cfg_.n_moe_layers) {
        if (err) *err = "moe_slot out of range";
        return false;
    }
    if (M == 0u || M > transport_.options().max_rows) {
        if (err) *err = "M out of valid [1 .. max_rows] range";
        return false;
    }
    if (x_sc == nullptr || x_shared == nullptr || u_ffn == nullptr) {
        if (err) *err = "Null input/output pointer passed to forward_layer";
        return false;
    }

    const MoeLayerParams& mp       = (*moe_layers_)[moe_slot];
    const uint32_t        dim      = cfg_.dim;
    const uint32_t        lat_dim  = cfg_.latent_dim;
    const uint32_t        n_exp    = cfg_.n_experts;
    const uint32_t        top_k    = std::min(cfg_.experts_top_k, n_exp);
    const uint32_t        exp_hid  = cfg_.expert_hidden_dim;
    const uint32_t        W        = plan_.world_size;
    const float           clamp    = cfg_.clamp_scale;
    const float           eps      = cfg_.rms_eps;
    const CodecOps*       cops     = has_codec_ops_ ? &codec_ops_ : nullptr;

    std::vector<const float*> active_x_sc;
    std::vector<float*>       active_logits_ptrs;
    std::vector<float*>       active_zin_ptrs;
    std::vector<uint32_t>     active_row_ids;
    active_x_sc.reserve(M);
    active_logits_ptrs.reserve(M);
    active_zin_ptrs.reserve(M);
    active_row_ids.reserve(M);

    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) {
            std::fill_n(topk_ids_.data() + static_cast<size_t>(m) * top_k, top_k, 0);
            std::fill_n(topk_weights_.data() + static_cast<size_t>(m) * top_k, top_k, 0.0f);
            std::fill_n(z_in_.data() + static_cast<size_t>(m) * lat_dim, lat_dim, 0.0f);
            std::fill_n(u_ffn + static_cast<size_t>(m) * dim, dim, 0.0f);
            continue;
        }
        active_row_ids.push_back(m);
        active_x_sc.push_back(x_sc + static_cast<size_t>(m) * dim);
        active_logits_ptrs.push_back(router_logits_.data() + static_cast<size_t>(m) * n_exp);
        active_zin_ptrs.push_back(z_in_.data() + static_cast<size_t>(m) * lat_dim);
    }

    const uint32_t n_active = static_cast<uint32_t>(active_row_ids.size());
    if (n_active == 0u) {
        if (out_metrics != nullptr) {
            *out_metrics = EpLayerMetrics{};
            out_metrics->moe_slot   = moe_slot;
            out_metrics->batch_rows = M;
            out_metrics->per_rank_hit_counts.assign(W, 0ull);
            out_metrics->per_rank_rows_dispatched.assign(W, 0ull);
            out_metrics->per_rank_shared_cols.assign(W, 0ull);
            out_metrics->per_rank_shared_weight_bytes.assign(W, 0ull);
        }
        return true;
    }

    // 1. Batched Router Gate + Latent `down_proj` on replicated trunk
    quantized_matmul_batch_exact(
        mp.gate, active_x_sc.data(), active_logits_ptrs.data(), n_active, e8p_table_, cops
    );
    quantized_matmul_batch_exact(
        mp.down_proj, active_x_sc.data(), active_zin_ptrs.data(), n_active, e8p_table_, cops
    );

    // Normalized Sigmoid Top-K selection (`routed_scale`)
    std::vector<float>    p_raw(n_exp, 0.0f);
    std::vector<uint32_t> order(n_exp, 0u);
    std::vector<uint64_t> rank_hits(W, 0ull);

    for (uint32_t m : active_row_ids) {
        const float* l_m  = router_logits_.data() + static_cast<size_t>(m) * n_exp;
        int32_t*     ids  = topk_ids_.data()      + static_cast<size_t>(m) * top_k;
        float*       wts  = topk_weights_.data()  + static_cast<size_t>(m) * top_k;

        for (uint32_t e = 0u; e < n_exp; ++e) {
            p_raw[e] = sigmoid_f32(l_m[e]);
            order[e] = e;
        }
        auto score_of = [&](uint32_t e) noexcept -> float {
            const float bias = (e < mp.router_biases.size()) ? mp.router_biases[e] : 0.0f;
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
        const float norm_sc = cfg_.routed_scale / (p_sum + 1e-20f);
        for (uint32_t r = 0u; r < top_k; ++r) {
            const uint32_t eid = order[r];
            ids[r] = static_cast<int32_t>(eid);
            wts[r] = p_raw[eid] * norm_sc;
            const uint8_t owner = plan_.owner_of(moe_slot, eid);
            if (owner < W) {
                ++rank_hits[owner];
            }
        }
    }

    // 2. Build compact routing bitmap (`W` bits per row)
    LatentEpTransport::build_routing_bitmap(
        M, top_k, topk_ids_.data(), active_mask, moe_slot, plan_, W,
        packed_bitmap_, row_rank_masks_
    );

    const uint32_t tile_sz = (exp_hid >= 128u && (exp_hid % 128u) == 0u)
                           ? 128u
                           : ((exp_hid >= 64u && (exp_hid % 64u) == 0u) ? 64u : exp_hid);
    const uint32_t n_tiles = (exp_hid + tile_sz - 1u) / tile_sz;
    struct alignas(64) PaddedU32 { uint32_t value = 0u; };
    std::vector<PaddedU32> rank_host_misses(W);

    // 3. Disjoint per-rank worker callback (concurrent across all `W` ranks)
    auto worker_fn = [&](LatentEpTransport::RankDispatchView& view) {
        const uint32_t p  = view.rank;
        const uint32_t hp = view.hit_row_count;

        // 3a) Routed Experts owned by rank `p`
        if (hp > 0u) {
            // Group `(local_row_idx, slot_r)` by `expert_id` for slab locality while preserving
            // per-row canonical slot `r` addition order into `view.z_partial_out`.
            struct LocalPair {
                uint32_t local_row;
                uint32_t slot_r;
                float    weight;
            };
            std::vector<std::vector<LocalPair>> pairs_by_expert(n_exp);
            float* pair_outs = rank_exp_out_[p].data();
            std::fill_n(pair_outs, static_cast<size_t>(hp) * top_k * lat_dim, 0.0f);

            for (uint32_t li = 0u; li < hp; ++li) {
                const uint32_t global_r = view.hit_rows[li];
                const int32_t* ids_r = topk_ids_.data()     + static_cast<size_t>(global_r) * top_k;
                const float*   wts_r = topk_weights_.data() + static_cast<size_t>(global_r) * top_k;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = ids_r[k];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < n_exp &&
                        plan_.owner_of(moe_slot, static_cast<uint32_t>(eid)) == p) {
                        pairs_by_expert[static_cast<uint32_t>(eid)].push_back(LocalPair{li, k, wts_r[k]});
                    }
                }
            }

            std::vector<const float*> exp_x_ptrs;
            std::vector<float*>       exp_h_ptrs;
            std::vector<const float*> exp_hc_ptrs;
            std::vector<float*>       exp_o_ptrs;
            std::vector<uint8_t>      tile_nz;
            std::vector<float>        z_fwht_tmp;

            for (uint32_t eid = 0u; eid < n_exp; ++eid) {
                const auto& plist = pairs_by_expert[eid];
                if (plist.empty()) continue;

                if (!plan_.is_vram_resident(moe_slot, eid)) {
                    ++rank_host_misses[p].value;
                }

                const QuantizedMatrix& w1 = mp.expert_w1[eid];
                const QuantizedMatrix& w2 = mp.expert_w2[eid];
                if (w1.empty() || w2.empty()) continue;

                const bool apply_w1_fwht = (eid < mp.expert_entries.size())
                                         ? mp.expert_entries[eid].w1_fwht128()
                                         : w1.fwht128;
                const bool apply_w2_fwht = (eid < mp.expert_entries.size())
                                         ? mp.expert_entries[eid].w2_fwht128()
                                         : w2.fwht128;

                const uint32_t B = static_cast<uint32_t>(plist.size());
                exp_x_ptrs.resize(B);
                exp_h_ptrs.resize(B);
                exp_hc_ptrs.resize(B);
                exp_o_ptrs.resize(B);
                tile_nz.assign(static_cast<size_t>(B) * n_tiles, 0u);

                if (apply_w1_fwht && lat_dim >= 128u && (lat_dim % 128u) == 0u) {
                    z_fwht_tmp.resize(static_cast<size_t>(B) * lat_dim);
                    for (uint32_t b = 0u; b < B; ++b) {
                        const float* z_src = view.z_in_packed_f32 + static_cast<size_t>(plist[b].local_row) * lat_dim;
                        float* z_dst = z_fwht_tmp.data() + static_cast<size_t>(b) * lat_dim;
                        std::copy_n(z_src, lat_dim, z_dst);
                        fwht128_blocks_inplace(z_dst, lat_dim);
                        exp_x_ptrs[b] = z_dst;
                    }
                } else {
                    for (uint32_t b = 0u; b < B; ++b) {
                        exp_x_ptrs[b] = view.z_in_packed_f32 + static_cast<size_t>(plist[b].local_row) * lat_dim;
                    }
                }

                for (uint32_t b = 0u; b < B; ++b) {
                    exp_h_ptrs[b]  = rank_exp_hidden_[p].data() + static_cast<size_t>(b) * exp_hid;
                    exp_hc_ptrs[b] = exp_h_ptrs[b];
                    const size_t po_idx = static_cast<size_t>(plist[b].local_row) * top_k + plist[b].slot_r;
                    exp_o_ptrs[b]  = pair_outs + po_idx * lat_dim;
                }

                // Batched `w1` across all rows hitting expert `eid` on rank `p`
                quantized_matmul_batch_exact(w1, exp_x_ptrs.data(), exp_h_ptrs.data(), B, e8p_table_, cops);

                for (uint32_t b = 0u; b < B; ++b) {
                    float* hm = exp_h_ptrs[b];
                    for (uint32_t h = 0u; h < exp_hid; ++h) {
                        hm[h] = clamped_relu2(hm[h], clamp);
                    }
                    uint8_t* tnz = tile_nz.data() + static_cast<size_t>(b) * n_tiles;
                    for (uint32_t t = 0u; t < n_tiles; ++t) {
                        const uint32_t k0 = t * tile_sz;
                        const uint32_t k1 = std::min(exp_hid, k0 + tile_sz);
                        bool nz = false;
                        for (uint32_t k = k0; k < k1; ++k) {
                            if (hm[k] != 0.0f) {
                                nz = true;
                                break;
                            }
                        }
                        tnz[t] = nz ? 1u : 0u;
                        if (nz && apply_w2_fwht && tile_sz == 128u) {
                            fwht128_blocks_inplace(hm + k0, 128u);
                        }
                    }
                }

                // Batched `w2` with zero-tile skip
                quantized_matmul_batch_skip_zero_tiles(
                    w2, exp_hc_ptrs.data(), exp_o_ptrs.data(), tile_nz.data(),
                    B, tile_sz, n_tiles, e8p_table_, cops
                );
            }

            // Accumulate partial `[hp, latent_dim]` in canonical ascending slot order `k`
            for (uint32_t li = 0u; li < hp; ++li) {
                const uint32_t global_r = view.hit_rows[li];
                const int32_t* ids_r = topk_ids_.data()     + static_cast<size_t>(global_r) * top_k;
                const float*   wts_r = topk_weights_.data() + static_cast<size_t>(global_r) * top_k;
                float*         zp    = view.z_partial_out   + static_cast<size_t>(li) * lat_dim;
                std::fill_n(zp, lat_dim, 0.0f);

                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = ids_r[k];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < n_exp &&
                        plan_.owner_of(moe_slot, static_cast<uint32_t>(eid)) == p) {
                        const float gw = wts_r[k];
                        const size_t po_idx = static_cast<size_t>(li) * top_k + k;
                        const float* po = pair_outs + po_idx * lat_dim;
                        for (uint32_t d = 0u; d < lat_dim; ++d) {
                            zp[d] += gw * po[d];
                        }
                    }
                }
            }
        }

        // 3b) Sharded `SharedExpert` (`shared_hidden_dim / W` columns per rank!)
        const SharedExpertRankShard& sh_shard = layer_shards_[moe_slot].shared_by_rank[p];
        if (sh_shard.col_count > 0u && !sh_shard.w1_shard.empty() && !sh_shard.w2_shard.empty()) {
            std::vector<const float*> sh_x_ptrs(n_active);
            std::vector<float*>       sh_h_ptrs(n_active);
            std::vector<const float*> sh_hc_ptrs(n_active);
            std::vector<float*>       sh_u_ptrs(n_active);

            for (uint32_t idx = 0u; idx < n_active; ++idx) {
                const uint32_t m = active_row_ids[idx];
                sh_x_ptrs[idx]  = view.x_shared_f32 + static_cast<size_t>(m) * dim;
                sh_h_ptrs[idx]  = rank_sh_hidden_[p].data() + static_cast<size_t>(idx) * sh_shard.col_count;
                sh_hc_ptrs[idx] = sh_h_ptrs[idx];
                sh_u_ptrs[idx]  = view.u_shared_out + static_cast<size_t>(m) * dim;
            }

            quantized_matmul_batch_exact(
                sh_shard.w1_shard, sh_x_ptrs.data(), sh_h_ptrs.data(), n_active, e8p_table_, cops
            );
            for (uint32_t idx = 0u; idx < n_active; ++idx) {
                float* h_ptr = sh_h_ptrs[idx];
                for (uint32_t h = 0u; h < sh_shard.col_count; ++h) {
                    h_ptr[h] = clamped_relu2(h_ptr[h], clamp);
                }
            }
