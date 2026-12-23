// pack: nemochonk_moe_tc.cu
#include "nemochonk_moe_tc_kernels.cuh"
void shortcut_moe_forward(
    gpu::Stream&            stream,
    const ModelConfig&      cfg,
    const MoeLayerParams&   params,
    uint32_t                moe_slot,
    const float*            x_sc,
    const float*            x_shared,
    float*                  u_ffn,
    MoeWorkspace&           ws,
    uint32_t                M,
    JoinWord*               join_word,
    uint64_t*               epoch_counter,
    const uint8_t*          active_mask,
    const uint8_t*          e8p_table,
    const CodecOps*         codec_ops,
    const TierDispatchHook* tier_hook
) {
    if (M == 0u) return;
    ws.ensure(M, cfg);

    // 1. Normalized Sigmoid Top-K Routing on `x_sc` (read from PRE-mixer `streams_pre`)
    moe_route_sigmoid_topk(
        stream, cfg, params, x_sc,
        ws.topk_ids.data(), ws.topk_weights.data(), ws.logits.data(),
        M, active_mask, e8p_table, codec_ops
    );

    // 2. Latent `down_proj` + grouped `w1 -> Clamped-ReLU^2 -> FWHT-128 -> zero-skip w2`
    //    + `JoinWord` CPU host-miss sync + unit-gain `RMSNorm_1` + `up_proj` + Shared Expert
    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim        = cfg.dim;
        const uint32_t latent_dim = cfg.latent_dim;
        const uint32_t n_experts  = cfg.n_experts;
        const uint32_t top_k      = std::min(cfg.experts_top_k, n_experts);
        const uint32_t exp_hid    = cfg.expert_hidden_dim;
        const uint32_t sh_hid     = cfg.shared_hidden_dim;
        const float    clamp      = cfg.clamp_scale;
        const float    eps        = cfg.rms_eps;

        // 2a) `z_in = x_sc @ down_proj^T`
        for (uint32_t m = 0u; m < M; ++m) {
            float* zm = ws.z_in.data() + static_cast<size_t>(m) * latent_dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(zm, latent_dim, 0.0f);
                continue;
            }
            const float* xm = x_sc + static_cast<size_t>(m) * dim;
            for (uint32_t d = 0u; d < latent_dim; ++d) {
                zm[d] = quantized_dot_row(params.down_proj, d, xm, e8p_table, codec_ops);
            }
        }

        // 2b) Optional tiering prepare hook
        const uint8_t* const* tiered_slabs = nullptr;
        if (tier_hook != nullptr && tier_hook->prepare_experts_fn != nullptr) {
            tiered_slabs = tier_hook->prepare_experts_fn(
                tier_hook->ctx, moe_slot, M, ws.topk_ids.data(), top_k, nullptr
            );
        }

        // 2c) Group active `(m, r)` pairs by expert ID for slab reuse while keeping
        //     per-pair accumulation deterministic for C1 vs C8 bitwise identity
        std::vector<std::vector<uint32_t>> expert_pairs(n_experts);
        for (uint32_t m = 0u; m < M; ++m) {
            if (active_mask != nullptr && active_mask[m] == 0u) continue;
            for (uint32_t r = 0u; r < top_k; ++r) {
                const int32_t eid = ws.topk_ids[static_cast<size_t>(m) * cfg.experts_top_k + r];
                if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
                    expert_pairs[static_cast<uint32_t>(eid)].push_back(m * cfg.experts_top_k + r);
                }
            }
        }

        const uint32_t tile_sz = (exp_hid >= 128u && (exp_hid % 128u) == 0u)
                               ? 128u
                               : ((exp_hid >= 64u && (exp_hid % 64u) == 0u) ? 64u : exp_hid);
        const uint32_t n_tiles = (exp_hid + tile_sz - 1u) / tile_sz;
        std::vector<uint8_t> tile_nonzero(n_tiles, 0u);

        std::vector<int32_t> host_tok_idx;
        std::vector<int32_t> host_exp_id;
        std::vector<float>   host_w;

        for (uint32_t e = 0u; e < n_experts; ++e) {
            const auto& pairs = expert_pairs[e];
            if (pairs.empty()) continue;

            // Resolve w1/w2 matrices from resident weights or tiered slab hook
            QuantizedMatrix w1_view;
            QuantizedMatrix w2_view;
            const QuantizedMatrix* w1_ptr = nullptr;
            const QuantizedMatrix* w2_ptr = nullptr;
            bool apply_w2_fwht = false;

            const bool has_entry = (e < params.expert_entries.size());
            if (tiered_slabs != nullptr && tiered_slabs[e] != nullptr && has_entry) {
                const StrataExpertEntryV11& ent = params.expert_entries[e];
                w1_view = QuantizedMatrix::from_external(exp_hid, latent_dim, ent.w1_code_id, tiered_slabs[e], ent.w1_fwht128());
                w2_view = QuantizedMatrix::from_external(latent_dim, exp_hid, ent.w2_code_id, tiered_slabs[e] + ent.w2_offset, ent.w2_fwht128());
                w1_ptr = &w1_view;
                w2_ptr = &w2_view;
                apply_w2_fwht = ent.w2_fwht128();
            } else if (e < params.expert_w1.size() && e < params.expert_w2.size() &&
                       !params.expert_w1[e].empty() && !params.expert_w2[e].empty()) {
                w1_ptr = &params.expert_w1[e];
                w2_ptr = &params.expert_w2[e];
                apply_w2_fwht = has_entry ? params.expert_entries[e].w2_fwht128() : w2_ptr->fwht128;
            }

            if (w1_ptr == nullptr || w2_ptr == nullptr) {
                for (uint32_t pr : pairs) {
                    const uint32_t m = pr / cfg.experts_top_k;
                    const uint32_t r = pr % cfg.experts_top_k;
                    host_tok_idx.push_back(static_cast<int32_t>(m));
                    host_exp_id.push_back(static_cast<int32_t>(e));
                    host_w.push_back(ws.topk_weights[pr]);
                    std::fill_n(ws.pair_out.data() + static_cast<size_t>(pr) * latent_dim, latent_dim, 0.0f);
                    (void)r;
                }
                continue;
            }

            for (uint32_t pr : pairs) {
                const uint32_t m = pr / cfg.experts_top_k;
                const float* zm  = ws.z_in.data() + static_cast<size_t>(m) * latent_dim;
                float*       hm  = ws.pair_hidden.data() + static_cast<size_t>(pr) * exp_hid;
                float*       om  = ws.pair_out.data()    + static_cast<size_t>(pr) * latent_dim;

                // w1 + Clamped-ReLU^2
                for (uint32_t h = 0u; h < exp_hid; ++h) {
                    const float z = quantized_dot_row(*w1_ptr, h, zm, e8p_table, codec_ops);
                    hm[h] = clamped_relu2(z, clamp);
                }

                // Zero-block skip detection + conditional FWHT-128 on non-zero 128-tiles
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
                    tile_nonzero[t] = nz ? 1u : 0u;
                    if (nz && apply_w2_fwht && tile_sz == 128u) {
                        fwht128_blocks_inplace(hm + k0, 128u);
                    }
                }

                // w2 with zero-block skip
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    om[d] = quantized_dot_row_skip_zero_tiles(
                        *w2_ptr, d, hm, tile_sz, tile_nonzero.data(), n_tiles, e8p_table, codec_ops
                    );
                }
            }
        }

        // 2d) Parallel JoinWord sync with external CPU host-miss callback (if any missing experts)
        std::fill_n(ws.host_partial.data(), static_cast<size_t>(M) * latent_dim, 0.0f);
        if (!host_tok_idx.empty() && tier_hook != nullptr && tier_hook->dispatch_host_experts_fn != nullptr) {
            JoinWord local_join;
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

        // 2e) Fixed-order combine (`r = 0..top_k-1`) + parameter-free unit-gain RMSNorm_1 + up_proj
        //     + Shared Expert (`x_shared`) -> `u_ffn = u_routed + u_shared`
        for (uint32_t m = 0u; m < M; ++m) {
            float* ym = u_ffn + static_cast<size_t>(m) * dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(ym, dim, 0.0f);
                continue;
            }

            float* zr = ws.z_routed.data() + static_cast<size_t>(m) * latent_dim;
            const float* hp = ws.host_partial.data() + static_cast<size_t>(m) * latent_dim;
            std::copy_n(hp, latent_dim, zr);

            for (uint32_t r = 0u; r < top_k; ++r) {
                const uint32_t pr = m * cfg.experts_top_k + r;
                const float    gw = ws.topk_weights[pr];
                const float*   po = ws.pair_out.data() + static_cast<size_t>(pr) * latent_dim;
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    zr[d] += gw * po[d];
                }
            }

            // Parameter-free unit-gain RMSNorm_1(z_routed, eps=1e-5f)
            float* zn = ws.z_norm.data() + static_cast<size_t>(m) * latent_dim;
            rmsnorm_row(zr, nullptr, zn, latent_dim, eps);

            // up_proj
            float* ur = ws.u_routed.data() + static_cast<size_t>(m) * dim;
            for (uint32_t i = 0u; i < dim; ++i) {
                ur[i] = quantized_dot_row(params.up_proj, i, zn, e8p_table, codec_ops);
            }

            // Shared Expert on `x_shared` (POST-mixer `streams_mid`)
            const float* xsh = x_shared + static_cast<size_t>(m) * dim;
            float*       sh  = ws.sh_hidden.data() + static_cast<size_t>(m) * sh_hid;
            float*       ush = ws.u_shared.data()  + static_cast<size_t>(m) * dim;
            const bool   has_shared = !params.shared_w1.empty() && !params.shared_w2.empty();
            if (has_shared) {
                for (uint32_t h = 0u; h < sh_hid; ++h) {
                    const float z = quantized_dot_row(params.shared_w1, h, xsh, e8p_table, codec_ops);
                    sh[h] = clamped_relu2(z, clamp);
                }
                for (uint32_t i = 0u; i < dim; ++i) {
                    ush[i] = quantized_dot_row(params.shared_w2, i, sh, e8p_table, codec_ops);
                }
            } else {
                std::fill_n(ush, dim, 0.0f);
            }

            for (uint32_t i = 0u; i < dim; ++i) {
                ym[i] = ur[i] + ush[i];
            }
        }
    });
}

} // namespace strata::nemochonk
